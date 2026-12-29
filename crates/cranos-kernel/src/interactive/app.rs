use std::sync::Arc;

use cranos_runtime::application::{Package, Session};
use cranos_runtime::kernel_services_hotpath::{
    InteractiveAppReportView, write_interactive_app_report_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::append_debug_str_into;
use cranos_runtime::lifecycle::{Command, Lifecycle};
use cranos_runtime::saved_apps::{Image, Journal, Rollback};
use cranpose::prelude::WindowState;

use crate::applications::Entry;
use crate::{elf_loader, sandbox};

use super::storage::{Esp, dirty, free, now};

pub(super) struct Revision {
    pub(super) build: u64,
    pub(super) program: Package,
    pub(super) labels: Arc<[String]>,
    pub(super) bytes: Vec<u8>,
    pub(super) plan: elf_loader::LoadedElfPlan,
    pub(super) needs_preview: bool,
}

impl Revision {
    pub(super) fn image(&self) -> Image<'_> {
        Image {
            build: self.build,
            source: &self.program.source,
            metadata: self.program.metadata(),
            elf: &self.bytes,
        }
    }

    pub(super) fn verify(&mut self, session: &Session) -> Result<(), String> {
        if self.needs_preview {
            self.program.preview(session, now(), &mut |args, buffer| {
                self.invoke(args, buffer)
            })?;
            self.needs_preview = false;
        }
        Ok(())
    }

    pub(super) fn invoke(&self, args: [u64; 4], buffer: &mut [u8]) -> Result<u64, String> {
        sandbox::exec_with_exchange(&self.bytes, &self.plan, args, buffer, 10)
            .map(|run| run.rax)
            .map_err(|e| {
                let mut msg = String::with_capacity(32);
                append_debug_str_into(&mut msg, &e);
                msg
            })
    }
}

pub(super) struct App {
    pub(super) name: String,
    pub(super) instance: u64,
    pub(super) current: Revision,
    pub(super) previous: Option<Revision>,
    pub(super) session: Session,
    pub(super) previous_state: Option<Session>,
    pub(super) draft: Option<String>,
    pub(super) life: Lifecycle,
    pub(super) fault: bool,
    pub(super) saved: Option<Journal>,
    pub(super) window: Option<WindowState>,
}

impl App {
    pub(super) fn entry(&self) -> Entry {
        Entry {
            name: self.name.clone(),
            status: self.life.status(),
            kind: "Native",
            controls: self.current.program.labels().to_vec(),
            pinned: self.saved.is_some(),
        }
    }

    pub(super) fn control(&mut self, cmd: Command<'_>) -> Result<(), String> {
        self.life.status().validate(cmd)?;
        match cmd {
            Command::Start | Command::Open => {
                self.current.verify(&self.session)?;
                self.life.start();
                if cmd == Command::Open {
                    self.life.attach();
                }
                dirty();
            }
            Command::Close { .. } => self.hide()?,
            Command::Invoke { control, input, .. } => self.invoke_control(control, input)?,
            Command::Stop { .. } => {
                if self.draft.is_some() {
                    return Err("finish the pending edit in the window".into());
                }
                let saved = self.session.snapshot(now());
                let frozen = Session::restore(&saved)?;
                if let Some(journal) = &mut self.saved {
                    journal.checkpoint(&mut Esp, self.current.build, saved)?;
                }
                self.session = frozen;
                self.window = None;
                self.life.stop();
                dirty();
            }
        }
        Ok(())
    }

    pub(super) fn checkpoint(&mut self) -> Result<(), String> {
        if let Some(journal) = &mut self.saved {
            journal.checkpoint(&mut Esp, self.current.build, self.session.snapshot(now()))?;
        }
        Ok(())
    }

    pub(super) fn save(&mut self) -> Result<(), String> {
        if self.draft.is_some() {
            return Err("apply or revert the draft before saving".into());
        }
        if self.saved.is_some() {
            return self.checkpoint();
        }
        let mut slots = free();
        let slot = slots
            .last_mut()
            .ok_or("no writable app slot on EFI partition")?;
        slot.publish(
            &mut Esp,
            &self.name,
            self.instance,
            self.current.image(),
            self.previous.as_ref().map(|rev| Rollback {
                image: rev.image(),
                separate: self.previous_state.as_ref().map(|s| s.snapshot(now())),
            }),
            self.session.snapshot(now()),
        )?;
        self.saved = slots.pop();
        dirty();
        Ok(())
    }

    pub(super) fn unpin(&mut self) -> Result<(), String> {
        if let Some(slot) = &mut self.saved {
            slot.forget(&mut Esp)?;
            free().push(self.saved.take().unwrap());
            dirty();
        }
        Ok(())
    }

    pub(super) fn undo(&mut self) -> Result<(), String> {
        if self.previous_state.is_some() && self.draft.is_some() {
            return Err("finish the pending edit before rollback".into());
        }
        let state = self.previous_state.as_ref().unwrap_or(&self.session);
        let previous = self.previous.as_mut().ok_or("no previous build")?;
        previous.verify(state)?;
        if let Some(journal) = &mut self.saved {
            journal.checkpoint(&mut Esp, previous.build, state.snapshot(now()))?;
        }
        if let Some(other) = &mut self.previous_state {
            core::mem::swap(&mut self.session, other);
        }
        core::mem::swap(&mut self.current, previous);
        self.fault = false;
        self.show();
        Ok(())
    }

    pub(super) fn hide(&mut self) -> Result<(), String> {
        self.checkpoint()?;
        #[cfg(feature = "wgpu-custom")]
        if let Some(surface) = self.life.status().surface {
            crate::wgpu_custom::revoke_surface_shaders(surface);
        }
        self.window = None;
        self.life.detach();
        dirty();
        Ok(())
    }

    pub(super) fn write_report_into(&self, now_ms: u64, out: &mut String) {
        write_interactive_app_report_into(
            &InteractiveAppReportView {
                name: &self.name,
                instance: self.instance,
                build_id: self.current.build,
                surface: self.life.status().surface.unwrap_or(0),
                draft: self.draft.is_some(),
                session: &self.session,
                now_ms,
                metadata: self.current.program.metadata(),
                source: &self.current.program.source,
                fault: self.fault,
                saved: self.saved.is_some(),
                undo_build_id: self.previous.as_ref().map_or(0, |r| r.build),
            },
            out,
        );
    }

    pub(super) fn report(&self) -> String {
        let mut out = String::with_capacity(
            160 + self.name.len()
                + self.current.program.metadata().len()
                + self.current.program.source.len(),
        );
        self.write_report_into(now(), &mut out);
        out
    }

    pub(super) fn press(&mut self, index: usize, input: Option<&str>) -> Result<(), String> {
        self.current.verify(&self.session)?;
        let result = self
            .current
            .program
            .press(&self.session, now(), index, input, &mut |args, buffer| {
                self.current.invoke(args, buffer)
            })
            .and_then(|next| {
                if let Some(journal) = &mut self.saved {
                    journal.checkpoint(&mut Esp, self.current.build, next.snapshot(now()))?;
                }
                self.life.start();
                self.session = next;
                self.draft = None;
                Ok(())
            });
        self.fault = result.is_err();
        dirty();
        result
    }

    pub(super) fn invoke_control(
        &mut self,
        button: &str,
        input: Option<&str>,
    ) -> Result<(), String> {
        let i = self
            .current
            .program
            .labels()
            .iter()
            .position(|s| s.eq_ignore_ascii_case(button))
            .ok_or("unknown control")?;
        if self.draft.is_some() {
            return Err("finish the pending edit in the window".into());
        }
        self.press(i, input)?;
        if self.session.input().is_some() && self.life.status().surface.is_some() {
            self.show();
        }
        Ok(())
    }

    pub(super) fn show(&mut self) {
        self.life.detach();
        self.life.attach();
        dirty();
    }
}
