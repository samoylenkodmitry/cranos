use alloc::string::String;

use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    BuilderReceiptOutcome, parse_builder_receipt_json, write_installer_no_result_err_into,
};
use cranos_runtime::linux_app::is_install_folder;
use cranos_runtime::ui_apps_drvhost_hotpath::write_joined2_into;

use crate::read_later::read_later;
use crate::storage_bridge::GuestFolder;

use super::super::state::{MAX_LEFT_FILES, images_dir};

pub(super) struct ParsedReceipt {
    pub(super) program: Option<String>,
    pub(super) label: Option<String>,
}

pub(super) async fn read_receipt(
    folder: &GuestFolder,
    package: &str,
    job_id: u64,
) -> Result<ParsedReceipt, String> {
    let raw = folder.read_text("CRANINST.OK", 4096).await.map_err(|e| {
        let mut err = String::with_capacity(40 + e.len());
        write_installer_no_result_err_into(&mut err, &e);
        err
    })?;
    let mut program = String::new();
    let mut label = String::new();
    let mut err_buf = String::new();
    match parse_builder_receipt_json(
        &raw,
        package,
        job_id,
        &mut program,
        &mut label,
        &mut err_buf,
    ) {
        BuilderReceiptOutcome::Ok {
            has_program,
            has_label,
        } => Ok(ParsedReceipt {
            program: has_program.then_some(program),
            label: has_label.then_some(label),
        }),
        BuilderReceiptOutcome::BrokenJson => Err(String::from("the builder left a broken result")),
        BuilderReceiptOutcome::WrongInstall => Err(String::from(
            "the builder left the result of another install",
        )),
        BuilderReceiptOutcome::BuildFailed => Err(err_buf),
    }
}

pub(super) async fn remove_install_folders(out_vol: &str) {
    let images = images_dir(out_vol);
    let list = read_later(|| crate::storage_bridge::try_list_dir_live(&images)).await;
    let Some(Ok(entries)) = list else {
        return;
    };
    let mut path = String::with_capacity(images.len() + 32);
    for entry in entries
        .iter()
        .filter(|e| e.is_dir && is_install_folder(&e.name))
    {
        write_joined2_into(&mut path, &images, "/", &entry.name);
        if let Err(error) = GuestFolder::new(out_vol, path.clone())
            .remove(MAX_LEFT_FILES)
            .await
        {
            crate::kprintln!("[installer] cannot remove {path}: {error}");
        }
    }
}
