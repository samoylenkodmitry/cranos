use alloc::string::String;

use cranos_runtime::home_mark::{
    ASK_AGAIN_NS, Folder, Question, STEP_ASK, STEP_FORGET, Start, compared_into,
};

use crate::storage_bridge;

use super::rpc::{request, send, submit};

/// Decides before the program starts and before anything touches the folder. `slot` names the copy.
/// Returns the number that the copy must have. No copy has 0.
pub async fn start(slot: &str, folder: &Folder, label: &str) -> u64 {
    let number = crate::vm_snapshot_host::saved_home_seq(slot);
    let answer = match number {
        None | Some(0) => None,
        Some(number) => Some(ask(number, folder, Some(label)).await),
    };
    let start = Start::decide(number, answer);
    // Nothing of the person is in a prepared copy.
    if !crate::vm_snapshot_host::is_prepared(slot) {
        let mut notice = String::new();
        if start.notice_into(label, &mut notice) {
            crate::kprintln!("[home-mark] {notice}");
            crate::zygote_bridge::set_notice(notice);
        }
    }
    match start {
        Start::Continue(number) => number,
        _ => 0,
    }
}

/// Returns false when somebody changed the home of a copy with this number. An unknown answer counts as
/// no change.
pub async fn may_continue(number: u64, home: Option<&str>) -> bool {
    let path = home.and_then(|path| cranos_runtime::vfs_bridge::parse_host_path(path).ok());
    let Some((vol, rel)) = path.and_then(|path| path.service_path()) else {
        return true;
    };
    let mut full_path = String::with_capacity(1 + vol.len() + rel.len());
    full_path.push('/');
    full_path.push_str(&vol);
    full_path.push_str(&rel);
    let folder = Folder {
        path: full_path,
        vol,
    };
    number != 0
        && Start::decide(Some(number), Some(ask(number, &folder, None).await)) != Start::Changed
}

async fn ask(number: u64, folder: &Folder, label: Option<&str>) -> i16 {
    let mut question = Question::new(crate::cpu::now_nanos());
    let mut msg = String::new();
    loop {
        let ticket = match submit(request(STEP_ASK, number, folder)) {
            Ok(ticket) => ticket,
            Err(status) => return status,
        };
        let reply = match storage_bridge::wait_for_rpc_async(ticket).await {
            Ok(reply) => reply,
            Err(status) => return status,
        };
        if !Question::goes_on(reply.status) {
            if compared_into(label.unwrap_or("A prepared program"), &reply, &mut msg) {
                crate::kprintln!("[home-mark] {msg}");
            }
            return reply.status;
        }
        let now = crate::cpu::now_nanos();
        if let Some(label) = label
            && question.notice_into(label, now, &mut msg)
        {
            crate::kprintln!("[home-mark] {msg}");
            crate::zygote_bridge::set_notice(core::mem::take(&mut msg));
        }
        while crate::cpu::now_nanos() < now + ASK_AGAIN_NS {
            cranos_runtime::checkpoint().await;
        }
    }
}

/// The copy with this number is gone.
pub fn forget(number: u64, folder: &Folder) {
    if number != 0 {
        send(request(STEP_FORGET, number, folder));
    }
}
