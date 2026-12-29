use super::state::BOOT;
use super::storage::{
    MAX_SLOT_META_WRITE_BYTES, banks_later, describe_later, metadata_later, read_image_later,
    replace_file_later,
};
use crate::fat32;
use alloc::{string::String, vec::Vec};
use cranos_boot_info::slots::*;
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    BootSlotDigestMismatchKind, write_boot_slot_digest_mismatch_into,
};
use cranos_runtime::kernel_zim_config_hotpath::decrement_trial_meta_into;

/// Requested kernel image source for warm kernel handoff (`POST /boot/warm-reboot`).
#[derive(Clone, Debug)]
pub enum WarmTarget {
    /// Mirrors `cranos-boot/src/slot_ab.rs`: armed Slot B trial -> legacy promoted B -> newest Stable bank.
    Auto,
    /// Staged Slot B candidate (`EFI/cranos/CRANOS_B.ELF` + `SLOTB.MET`).
    SlotB,
    /// Newest verified Stable bank (`STABLE0.ELF` or `STABLE1.ELF`).
    Stable,
    /// Explicit ESP/FAT32 file path verified against a caller-supplied SHA-256 digest.
    Path { path: String },
}

pub(crate) struct PendingTrialDebit {
    meta: Candidate,
    raw: Vec<u8>,
    generation: u64,
}

pub(crate) struct WarmBootSelection {
    pub target_label: &'static str,
    pub active_slot: u8,
    pub elf_bytes: Vec<u8>,
    pub expected_sha256: [u8; 32],
    pub update: BootUpdate,
    pub pending_trial_debit: Option<PendingTrialDebit>,
}

fn require_optional_digest(expected: Option<[u8; 32]>, actual: [u8; 32]) -> Result<(), String> {
    if let Some(want) = expected
        && want != actual
    {
        let mut msg = String::with_capacity(184);
        write_boot_slot_digest_mismatch_into(
            &mut msg,
            BootSlotDigestMismatchKind::SlotImage,
            &want,
            &actual,
        );
        return Err(msg);
    }
    Ok(())
}

pub(crate) async fn load_warm_handoff_target_later(
    target: WarmTarget,
    expected_sha256: Option<[u8; 32]>,
    consume_try: bool,
) -> Result<WarmBootSelection, String> {
    match target {
        WarmTarget::Path { path } => {
            let expected = expected_sha256.ok_or_else(|| {
                String::from("explicit path warm-reboot requires a 64-hex expected sha256 digest")
            })?;
            let data = fat32::read_complete_later(&path, MAX_IMAGE).await?;
            let image = describe_later(&data).await?;
            if image.hash != expected {
                let mut msg = String::with_capacity(180);
                write_boot_slot_digest_mismatch_into(
                    &mut msg,
                    BootSlotDigestMismatchKind::TargetElf,
                    &expected,
                    &image.hash,
                );
                return Err(msg);
            }
            let boot = BOOT.get();
            let active_slot = boot.map_or(RECOVERY, |b| b.slot);
            let generation = boot.and_then(|b| b.update).map_or(0, |u| u.generation);
            Ok(WarmBootSelection {
                target_label: "Path",
                active_slot,
                elf_bytes: data,
                expected_sha256: expected,
                update: BootUpdate::verified(generation, expected),
                pending_trial_debit: None,
            })
        }
        WarmTarget::SlotB => {
            let raw = metadata_later(TRIAL_META)
                .await?
                .ok_or_else(|| String::from("Slot B metadata (SLOTB.MET) not present on ESP"))?;
            let meta = Candidate::decode(&raw)
                .ok_or_else(|| String::from("Slot B metadata (SLOTB.MET) is malformed"))?;
            if meta.image.size == 0 {
                return Err(String::from("Slot B is cleared (no candidate staged)"));
            }
            require_optional_digest(expected_sha256, meta.image.hash)?;
            let (data, image) = read_image_later(TRIAL_IMAGE).await?;
            if image != meta.image {
                return Err(String::from(
                    "CRANOS_B.ELF size or SHA-256 does not match SLOTB.MET",
                ));
            }
            let records = banks_later().await?;
            let current = records[newest_first(&records)[0]];
            let next_gen = current
                .map_or(0, |s| s.generation)
                .checked_add(1)
                .ok_or_else(|| String::from("stable generation overflow"))?;
            let (update, pending_trial_debit) = if consume_try && !meta.promoted && meta.tries > 0 {
                (
                    BootUpdate::trial(next_gen, meta.image.hash, &raw),
                    Some(PendingTrialDebit {
                        meta,
                        raw,
                        generation: next_gen,
                    }),
                )
            } else {
                (BootUpdate::verified(0, meta.image.hash), None)
            };
            Ok(WarmBootSelection {
                target_label: "B",
                active_slot: CANDIDATE,
                elf_bytes: data,
                expected_sha256: meta.image.hash,
                update,
                pending_trial_debit,
            })
        }
        WarmTarget::Stable => {
            let records = banks_later().await?;
            for idx in newest_first(&records) {
                let Some(stable) = records[idx] else {
                    continue;
                };
                let (data, image) = match read_image_later(BANKS[idx].1).await {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if image != stable.image {
                    continue;
                }
                require_optional_digest(expected_sha256, stable.image.hash)?;
                return Ok(WarmBootSelection {
                    target_label: "Stable",
                    active_slot: STABLE,
                    elf_bytes: data,
                    expected_sha256: stable.image.hash,
                    update: BootUpdate::verified(stable.generation, stable.image.hash),
                    pending_trial_debit: None,
                });
            }
            Err(String::from("no verified Stable kernel bank found on ESP"))
        }
        WarmTarget::Auto => {
            let records = banks_later().await?;
            let order = newest_first(&records);
            let current = records[order[0]];
            let candidate = match metadata_later(TRIAL_META).await? {
                Some(raw) => Candidate::decode(&raw).map(|meta| (meta, raw)),
                None => None,
            };

            // 1. Legacy promoted Slot B (pre-migration installation with no Stable banks).
            if let Some((meta, _)) = &candidate
                && meta.image.size > 0
                && meta.promoted
                && current.is_none()
            {
                require_optional_digest(expected_sha256, meta.image.hash)?;
                let (data, image) = read_image_later(TRIAL_IMAGE).await?;
                if image == meta.image {
                    return Ok(WarmBootSelection {
                        target_label: "B",
                        active_slot: CANDIDATE,
                        elf_bytes: data,
                        expected_sha256: meta.image.hash,
                        update: BootUpdate::verified(0, meta.image.hash),
                        pending_trial_debit: None,
                    });
                }
            }

            // 2. Armed Slot B trial (tries > 0 and not superseded by an intact newest Stable bank
            //    matching the same image, mirroring `cranos-boot/src/slot_ab.rs`).
            if let Some((meta, raw)) = candidate
                && meta.image.size > 0
                && meta.tries > 0
                && let Some(generation) = current.map_or(0, |s| s.generation).checked_add(1)
            {
                let superseded_by_intact_stable = match current {
                    Some(s) if s.image == meta.image => read_image_later(BANKS[order[0]].1)
                        .await
                        .is_ok_and(|(_, img)| img == s.image),
                    _ => false,
                };
                if !superseded_by_intact_stable {
                    require_optional_digest(expected_sha256, meta.image.hash)?;
                    let (data, image) = read_image_later(TRIAL_IMAGE).await?;
                    if image != meta.image {
                        return Err(String::from(
                            "CRANOS_B.ELF size or SHA-256 does not match SLOTB.MET",
                        ));
                    }
                    let (update, pending) = if consume_try {
                        (
                            BootUpdate::trial(generation, meta.image.hash, &raw),
                            Some(PendingTrialDebit {
                                meta,
                                raw,
                                generation,
                            }),
                        )
                    } else {
                        (BootUpdate::verified(generation, meta.image.hash), None)
                    };
                    return Ok(WarmBootSelection {
                        target_label: "B",
                        active_slot: CANDIDATE,
                        elf_bytes: data,
                        expected_sha256: meta.image.hash,
                        update,
                        pending_trial_debit: pending,
                    });
                }
            }

            // 3. Newest verified Stable bank.
            for idx in order {
                let Some(stable) = records[idx] else {
                    continue;
                };
                let (data, image) = match read_image_later(BANKS[idx].1).await {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if image == stable.image {
                    require_optional_digest(expected_sha256, stable.image.hash)?;
                    return Ok(WarmBootSelection {
                        target_label: "Stable",
                        active_slot: STABLE,
                        elf_bytes: data,
                        expected_sha256: stable.image.hash,
                        update: BootUpdate::verified(stable.generation, stable.image.hash),
                        pending_trial_debit: None,
                    });
                }
            }

            Err(String::from(
                "no verified Slot B or Stable kernel ELF staged on ESP (stage Slot B or pass path + sha256; cold POST /reboot remains available)",
            ))
        }
    }
}

pub(crate) async fn commit_trial_debit_later(
    debit: PendingTrialDebit,
) -> Result<BootUpdate, String> {
    let next_tries = debit
        .meta
        .tries
        .checked_sub(1)
        .ok_or_else(|| String::from("Slot B has no remaining trial attempts"))?;
    let text = core::str::from_utf8(&debit.raw)
        .map_err(|_| String::from("SLOTB.MET is not valid UTF-8"))?;
    let mut rebuilt = String::with_capacity(text.len());
    decrement_trial_meta_into(text, next_tries, &mut rebuilt).map_err(String::from)?;
    let updated = rebuilt.into_bytes();
    if Candidate::decode(&updated).is_none() {
        return Err(String::from("decremented SLOTB.MET failed validation"));
    }
    let update = BootUpdate::trial(debit.generation, debit.meta.image.hash, &updated);
    replace_file_later(TRIAL_META, updated, MAX_SLOT_META_WRITE_BYTES).await?;
    Ok(update)
}
