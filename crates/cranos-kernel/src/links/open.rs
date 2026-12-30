use alloc::string::String;

use cranos_runtime::guest_request::{LinkRequest, link_page};
use cranos_runtime::intent::{IntentTarget, NativeHandler};
use cranos_runtime::kernel_apps_bridge_hotpath::{
    write_link_open_error_into, write_link_page_rel_into,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::program_types::{Opens, opens_of};

use crate::desktop::AppId;
use crate::open_wait::{self, Image, Open};
use crate::shell_ui::Shared;
use crate::ui::UiAction;
use crate::{app_registry, guest_requests, intents, live_window, system_config, tools};

use super::poll::{Question, find_installed, say};

/// Opens a link that waited for the storage service.
pub fn open_after_wait(shared: &Shared, question: &Question) {
    start(shared, question, true);
}

/// Opens the address of a question. `allow` means that the person wants no more questions about
/// this pair of programs in this session.
pub fn open(shared: &Shared, question: &Question, allow: bool) {
    if allow {
        guest_requests::allow(question.request.sender, question.target.clone());
    }
    start(shared, question, false);
}

fn start(shared: &Shared, question: &Question, waited: bool) {
    let Question {
        request,
        target,
        program,
        ..
    } = question;
    let window = match target {
        IntentTarget::Native(NativeHandler::WebReader) => {
            shared
                .borrow_mut()
                .actions
                .push(UiAction::WebFetch(request.link.address.clone()));
            AppId::Web
        }
        IntentTarget::Native(_) => return,
        IntentTarget::Container { key } => {
            // Before a look at the image, the desktop does not know if the program takes links.
            let catalog = live_window::catalog();
            let opened = find_installed(&catalog, key)
                .ok_or_else(|| String::from("it is not installed"))
                .and_then(|index| {
                    let entry = &catalog[index];
                    let image = open_wait::image(index, entry, waited);
                    if image == Image::Later {
                        return open_wait::hold(entry, Open::Link(question.clone()), "The address")
                            .map(Some);
                    }
                    open_in_container(index, entry, image, request).map(|()| None)
                });
            match opened {
                Ok(None) => {}
                Ok(Some(note)) => return say(shared, note),
                Err(reason) => {
                    let mut msg = String::with_capacity(program.len() + reason.len() + 26);
                    write_link_open_error_into(&mut msg, program, &reason);
                    return say(shared, msg);
                }
            }
            live_window::raise_program(program);
            AppId::Guest
        }
    };
    let mut s = shared.borrow_mut();
    s.desktop.open_or_focus(window);
    s.actions.push(UiAction::WinOpen(window));
    s.notify();
}

fn open_in_container(
    index: usize,
    entry: &Entry,
    image: Image,
    request: &LinkRequest,
) -> Result<(), String> {
    let address = &request.link.address;
    if live_window::deliver_link_to_running(index, address) {
        return Ok(());
    }
    let temporary = system_config::default_temporary(entry);
    let takes_links = image == Image::Unreadable
        || opens_of(&app_registry::program_types(), entry).is_some_and(Opens::is_told);
    let started = if takes_links {
        intents::check_not_running(index, entry)?;
        tools::start_guest_with_link(index, temporary, address.clone())
    } else {
        // An image from an older builder takes files and no links.
        let mut rel = String::with_capacity(36);
        write_link_page_rel_into(&mut rel, cranos_runtime::lifecycle::allocate_id());
        let page = link_page(&request.link).into_bytes();
        match live_window::deliver_open_file_to_running(index, &rel, page) {
            Ok(_) => return Ok(()),
            Err(page) => {
                intents::check_not_running(index, entry)?;
                tools::start_guest_with_file(Some(index), temporary, Some((rel, page)))
            }
        }
    };
    started
        .strip_prefix("error: ")
        .map_or(Ok(()), |reason| Err(reason.into()))
}
