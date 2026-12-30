use alloc::boxed::Box;
use alloc::string::String;

use cranos_runtime::installer::{InstallStage, StorageWait};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_installer_already_installing_err_into, write_installer_invalid_pkg_err_into,
    write_installer_starting_storage_status_into, write_installer_stopping_err_into,
};

use crate::net::HttpClient;
use crate::read_later::read_later;

use super::super::state::{
    Done, InstallOptions, PackageSource, Plan, ReadOutcome, Reads, STATE, WORK, sync_install_flags,
    valid_package_name,
};
use super::images::read_images;

/// Installs the selected package. Returns the message for the person. There is none when the page asks
/// about the container first, see [`TargetChoice::install_pressed`], and while the install reads its images.
pub fn install_selected(confirmed: bool) -> Option<String> {
    let Some(opts) = selected_options() else {
        return Some(String::from("Select an Arch or AUR package first."));
    };
    if !STATE
        .lock()
        .target
        .install_pressed(opts.source == PackageSource::Aur, confirmed)
    {
        return None;
    }
    match start_install(opts, None) {
        Ok(message) => message,
        Err(message) => Some(message),
    }
}

fn selected_options() -> Option<InstallOptions> {
    let st = STATE.lock();
    let (pkg, source) = st.search.selected.as_ref()?;
    Some(InstallOptions {
        package: pkg.clone(),
        source: *source,
        target_container: st.target.container().map(String::from),
        web: st.web,
        gpu: st.gpu,
        audio: st.audio,
        persistent_home: st.persistent_home,
        auto_clipboard: st.auto_clipboard,
    })
}

pub(in crate::app_installer) fn start_install(
    opts: InstallOptions,
    client: Option<HttpClient>,
) -> Result<Option<String>, String> {
    if !valid_package_name(&opts.package) {
        let mut err = String::with_capacity(32 + opts.package.len());
        write_installer_invalid_pkg_err_into(&mut err, &opts.package);
        return Err(err);
    }
    {
        let st = STATE.lock();
        let waits = st.storage_wait.as_ref().map(|wait| &wait.package);
        if let Some(package) = waits.or(st.reads.as_ref().map(|reads| &reads.package)) {
            let mut err = String::with_capacity(24 + package.len());
            write_installer_already_installing_err_into(&mut err, package);
            return Err(err);
        }
        if let Some(cur) = st.lifecycle.active() {
            if cur.stage == InstallStage::Cancelling {
                let mut err = String::with_capacity(72 + cur.package.len());
                write_installer_stopping_err_into(&mut err, &cur.package);
                return Err(err);
            }
            let mut err = String::with_capacity(24 + cur.package.len());
            write_installer_already_installing_err_into(&mut err, &cur.package);
            return Err(err);
        }
    }
    let plan = Plan::new(&opts)?;
    let job_id = getrandom::u64()
        .map_err(|_| "no random number for the install")?
        .max(1);
    let (package, started_ns) = (opts.package.clone(), crate::cpu::now_nanos());
    if (plan.in_use() || opts.source == PackageSource::Aur || plan.needs_storage_service)
        && !crate::storage_bridge::is_service_ready()
    {
        crate::tools::start_storage_service_vm()?;
        let mut status = String::with_capacity(56 + package.len());
        write_installer_starting_storage_status_into(&mut status, &package);
        let mut st = STATE.lock();
        st.search.status = status.clone();
        st.search.error = None;
        st.storage_wait = Some(StorageWait {
            job_id,
            package,
            started_ns,
            payload: opts,
        });
        sync_install_flags(&st);
        return Ok(Some(status));
    }
    {
        let mut st = STATE.lock();
        st.reads = Some(Reads {
            job_id,
            package,
            started_ns,
            client,
        });
        sync_install_flags(&st);
    }
    WORK.lock().start(async move {
        let images = read_later(|| read_images(&opts, &plan)).await;
        Done::Read(Box::new(ReadOutcome { opts, plan, images }))
    });
    Ok(None)
}
