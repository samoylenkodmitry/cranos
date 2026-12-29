use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::parse_toolchain_selection_json;
use cranos_runtime::source_store::frozen::{ClosureReport, LoadedFrozen, Plan, Volume};
use cranos_runtime::toolchain::Id;
use cranos_runtime::worker::Workspace;

use super::disk::{Disk, Result, disks, open};

pub struct FrozenInputs {
    disk: Disk,
    volume: Volume,
}

impl FrozenInputs {
    pub fn index(&self) -> &cranos_runtime::source_store::Index {
        self.volume.index()
    }

    pub async fn verify_closure(&mut self, plan: &Plan) -> Result<ClosureReport> {
        self.volume.verify_closure(&mut self.disk, plan).await
    }

    pub async fn grant(&mut self, plan: &Plan, i: usize, ws: Workspace) -> Result<Workspace> {
        self.volume.grant_unit(&mut self.disk, plan, i, ws).await
    }

    pub async fn load_build_script(&mut self, path: &str) -> Result<Vec<u8>> {
        self.volume.load_build_script(&mut self.disk, path).await
    }

    pub async fn load_macro_worker(&mut self, path: &str) -> Result<Vec<u8>> {
        self.volume.load_macro_worker(&mut self.disk, path).await
    }

    pub async fn grant_build_script_workspace(
        &mut self,
        plan: &Plan,
        i: usize,
    ) -> Result<Workspace> {
        self.volume
            .grant_build_script_workspace(&mut self.disk, plan, i)
            .await
    }
}

pub async fn open_frozen_volume(pin: Id, compiler: Id) -> Result<(LoadedFrozen, FrozenInputs)> {
    let (loaded, inputs) = load_frozen(pin, compiler).await?;
    let inputs = inputs.ok_or("stage3 verification requires a scoped v5 frozen source volume")?;
    Ok((loaded, inputs))
}

pub async fn load_frozen(pin: Id, compiler: Id) -> Result<(LoadedFrozen, Option<FrozenInputs>)> {
    let mut found = None;
    for disk in disks() {
        let mut disk = disk?;
        if let Some(volume) = Volume::open(&mut disk, pin).await? {
            if found.is_some() {
                return Err("ambiguous frozen source volume");
            }
            found = Some((disk, volume));
        }
    }
    let (mut disk, volume) = found.ok_or("pinned frozen source volume not found")?;
    let loaded = volume.load(&mut disk, compiler).await?;
    let inputs = volume.is_scoped().then_some(FrozenInputs { disk, volume });
    Ok((loaded, inputs))
}

pub struct Selection {
    pin: Id,
    commit: String,
    files: Vec<String>,
}

impl Selection {
    pub fn parse_json(raw: &str) -> Result<Self> {
        let parsed = parse_toolchain_selection_json(raw)?;
        Ok(Self {
            pin: parsed.pin,
            commit: parsed.commit,
            files: parsed.files,
        })
    }

    pub async fn grant_with_executable(
        self,
        workspace: Workspace,
        executable: Option<&str>,
    ) -> Result<(Workspace, Option<Vec<u8>>)> {
        let (mut disk, catalog) = open(self.pin).await?;
        if self.commit != catalog.commit {
            return Err("incompatible rustc commit");
        }
        catalog
            .grant_with_executable(&mut disk, workspace, &self.files, executable)
            .await
    }
}
