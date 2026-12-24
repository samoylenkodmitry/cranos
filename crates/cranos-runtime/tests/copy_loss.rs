use cranos_runtime::copy_loss::{Loss, only_in_ram};

#[test]
fn each_reason_names_the_program_and_the_lost_text() {
    let reasons = [
        (Loss::Refused, "Notes started new after a change of CranOS or of Notes."),
        (Loss::HomeChanged, "Notes started new, because its files changed."),
        (Loss::HomeUnknown, "Notes started new, because CranOS could not check its files."),
        (Loss::Unreadable, "Notes started new, because CranOS cannot read its saved memory."),
        (Loss::Stuck, "Notes started new, because CranOS cannot write to the disk with its saved memory."),
        (Loss::DiskFull, "Notes starts new next time, because the disk has no place for its memory."),
        (Loss::NotWritten, "Notes starts new next time, because CranOS could not write its memory."),
        (Loss::RamFull, "Notes starts new next time, because the computer needed its memory."),
        (Loss::Failed, "Notes starts new next time, because it could not go on with its saved memory."),
    ];
    for (loss, why) in reasons {
        assert_eq!(loss.text("Notes"), format!("{why} Text that you did not save in it before is gone."));
    }
}

#[test]
fn a_memory_that_is_only_in_the_ram_is_not_gone_yet() {
    assert_eq!(
        only_in_ram("Notes", true),
        "The disk has no place for the memory of Notes. Open Notes and save your text before you restart the computer."
    );
    assert!(only_in_ram("Notes", false).starts_with("CranOS cannot write the memory of Notes to the disk. Open"));
}
