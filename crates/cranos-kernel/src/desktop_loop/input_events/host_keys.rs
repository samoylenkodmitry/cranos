use alloc::string::String;

use crate::input::{KeyCode, KeyedEvent};
use crate::ui::UiAction;
use crate::{desktop, fields, files_ui};

use super::super::DesktopLoop;

impl DesktopLoop {
    pub(super) fn handle_unhandled_host_key(
        &mut self,
        keyed: &KeyedEvent,
        key: KeyCode,
        ctrl: bool,
        alt: bool,
    ) {
        let repeat = keyed.repeat;
        let (in_chooser, in_triage, active_input) = {
            let s = self.shared.borrow();
            (
                s.desktop.is_focused(desktop::AppId::Models),
                s.desktop.is_focused(desktop::AppId::Triage),
                s.desktop.active_input,
            )
        };
        let in_triage_text = in_triage && active_input != desktop::InputTarget::None;
        let moves = matches!(
            key,
            KeyCode::Up | KeyCode::Down | KeyCode::PageUp | KeyCode::PageDown
        );
        // A field gets the typed letter. The shortcuts below compare the Latin one.
        match keyed.shortcut(key) {
            // Files knows Enter and Escape for a name.
            _ if (moves || !repeat)
                && files_ui::key(&self.shared, key, ctrl, alt, self.ui.modifiers().shift) => {}
            // The field with the focus comes first. The page gets Home and End only without one.
            _ if fields::key(&self.shared, key, self.ui.modifiers().shift, ctrl, alt) => {}
            _ if repeat && !moves => {}
            KeyCode::F9 => {
                self.shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::ToggleTriage);
            }
            KeyCode::F5 => {
                self.shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::CyclePowerProfile);
            }
            KeyCode::F7 => {
                let mut s = self.shared.borrow_mut();
                if s.desktop.is_focused(desktop::AppId::Models) && s.sys.has_model {
                    s.actions.push(UiAction::CloseModelChooser);
                } else {
                    s.actions.push(UiAction::OpenModelChooser);
                }
            }
            KeyCode::F8 => {
                self.shared.borrow_mut().actions.push(UiAction::ToggleRing0);
            }
            KeyCode::PageUp => {
                self.shared.borrow_mut().scroll_by(-260.0);
            }
            KeyCode::PageDown => {
                self.shared.borrow_mut().scroll_by(260.0);
            }
            KeyCode::Escape if self.shared.borrow().desktop.has_popover() => {
                let mut s = self.shared.borrow_mut();
                s.desktop.close_popovers();
                s.notify();
            }
            KeyCode::Up if in_triage && !in_triage_text => {
                self.shared.borrow_mut().scroll_by(-90.0);
            }
            KeyCode::Down if in_triage && !in_triage_text => {
                self.shared.borrow_mut().scroll_by(90.0);
            }
            KeyCode::Home if in_triage && !in_triage_text => {
                self.shared.borrow_mut().scroll_to_top();
            }
            KeyCode::End if in_triage && !in_triage_text => {
                self.shared
                    .borrow_mut()
                    .scroll_app_to_end(desktop::AppId::Triage);
            }
            KeyCode::Escape if in_triage && !in_triage_text => {
                self.shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::ToggleTriage);
            }
            KeyCode::Char('r' | 'R') if in_triage && !in_triage_text && !ctrl && !alt => {
                self.shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::RefreshTriage);
            }
            _ if in_triage && !in_triage_text => {}
            KeyCode::Char(c @ '1'..='9') if in_chooser && !ctrl && !alt => {
                let idx = (c as usize) - ('1' as usize);
                let mut s = self.shared.borrow_mut();
                if idx < s.discovered_models.len() {
                    s.actions.push(UiAction::LoadModel(idx));
                }
            }
            KeyCode::Char('r' | 'R') if in_chooser && !ctrl && !alt => {
                self.shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::RescanModels);
            }
            KeyCode::Escape if in_chooser => {
                let mut s = self.shared.borrow_mut();
                if s.loading_progress.is_some() {
                    s.actions.push(UiAction::StopGeneration);
                } else if s.sys.has_model {
                    s.actions.push(UiAction::CloseModelChooser);
                }
            }
            _ if in_chooser => {}
            KeyCode::Char(c) if ctrl && (c == 'c' || c == 'C') => {
                if !keyed.stop_consumed {
                    self.shared
                        .borrow_mut()
                        .actions
                        .push(UiAction::StopGeneration);
                }
            }
            KeyCode::Char('s' | 'S')
                if ctrl
                    && self
                        .shared
                        .borrow()
                        .desktop
                        .is_focused(desktop::AppId::Editor) =>
            {
                self.shared.borrow_mut().actions.push(UiAction::EditorSave);
            }
            KeyCode::Char('f' | 'F')
                if ctrl
                    && self
                        .shared
                        .borrow()
                        .desktop
                        .is_focused(desktop::AppId::Files) =>
            {
                let mut s = self.shared.borrow_mut();
                s.desktop.active_input = desktop::InputTarget::FilesSearch;
                s.notify();
            }
            KeyCode::Char(c) if ctrl && (c == 'l' || c == 'L') => {
                if active_input == desktop::InputTarget::TerminalCmd {
                    self.shared
                        .borrow_mut()
                        .actions
                        .push(UiAction::TerminalExec(String::from("clear")));
                } else {
                    self.shared.borrow_mut().actions.push(UiAction::ClearChat);
                }
            }
            KeyCode::Up => {
                self.shared.borrow_mut().scroll_by(-90.0);
            }
            KeyCode::Down => {
                self.shared.borrow_mut().scroll_by(90.0);
            }
            KeyCode::Home => {
                self.shared.borrow_mut().scroll_to_top();
            }
            KeyCode::End => {
                let focused = self.shared.borrow().desktop.focused();
                if let Some(fid) = focused {
                    self.shared.borrow_mut().scroll_app_to_end(fid);
                }
            }
            KeyCode::Enter => match active_input {
                desktop::InputTarget::ChatDraft => {
                    let draft = self.shared.borrow().draft.clone();
                    if !draft.trim().is_empty() {
                        self.shared
                            .borrow_mut()
                            .actions
                            .push(UiAction::SendPrompt(draft));
                    }
                }
                desktop::InputTarget::KiwixQuery => {
                    self.shared.borrow_mut().actions.push(UiAction::KiwixSearch);
                }
                desktop::InputTarget::FilesSearch => {
                    self.shared.borrow_mut().actions.push(UiAction::FilesQuery);
                }
                desktop::InputTarget::FilesName | desktop::InputTarget::EditorBody => {}
                desktop::InputTarget::EditorName => {
                    self.shared.borrow_mut().actions.push(UiAction::EditorSave);
                }
                desktop::InputTarget::WebQuery => {
                    self.shared.borrow_mut().actions.push(UiAction::WebGo);
                }
                desktop::InputTarget::TerminalCmd => {
                    let mut s = self.shared.borrow_mut();
                    match s.terminal.take_submission() {
                        Some(Ok(cmd)) => s.actions.push(UiAction::TerminalExec(cmd)),
                        Some(Err(())) => s.actions.push(UiAction::TerminalOverflow),
                        None => {}
                    }
                }
                desktop::InputTarget::WifiSsid | desktop::InputTarget::WifiPassphrase => {
                    self.shared.borrow_mut().actions.push(UiAction::WifiConnect);
                }
                desktop::InputTarget::ContainerLabel => {
                    self.shared
                        .borrow_mut()
                        .actions
                        .push(UiAction::SaveContainerDraft);
                }
                desktop::InputTarget::InstallerQuery => {
                    self.shared
                        .borrow_mut()
                        .actions
                        .push(UiAction::InstallerSearch);
                }
                desktop::InputTarget::None => {
                    let mut s = self.shared.borrow_mut();
                    if s.desktop.is_focused(desktop::AppId::Files)
                        && let Some(open) = s.files.open_selected()
                    {
                        s.actions.push(open);
                    }
                }
            },
            KeyCode::Escape if files_ui::leave(&self.shared) => {}
            KeyCode::Escape => {
                let mut s = self.shared.borrow_mut();
                if s.desktop.active_input == desktop::InputTarget::WifiPassphrase {
                    s.wifi.clear_passphrase();
                    s.desktop.active_input = desktop::InputTarget::None;
                    s.notify();
                } else if matches!(
                    s.desktop.active_input,
                    desktop::InputTarget::WifiSsid
                        | desktop::InputTarget::ContainerLabel
                        | desktop::InputTarget::InstallerQuery
                ) {
                    s.desktop.active_input = desktop::InputTarget::None;
                    s.notify();
                } else if !keyed.stop_consumed {
                    s.actions.push(UiAction::StopGeneration);
                }
            }
            KeyCode::F1 => {
                self.shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::ToggleThinking);
            }
            KeyCode::F2 => {
                self.shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::RunBenchmark);
            }
            KeyCode::F3 => {
                self.shared.borrow_mut().actions.push(UiAction::ClearChat);
            }
            KeyCode::F4 => {
                self.shared.borrow_mut().actions.push(UiAction::CycleLoopCd);
            }
            KeyCode::F6 => {
                self.shared.borrow_mut().actions.push(UiAction::ToggleTools);
            }
            _ => {}
        }
    }
}
