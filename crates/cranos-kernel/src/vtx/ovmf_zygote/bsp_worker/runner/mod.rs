mod dispatch;
mod irq;
mod run;
mod setup;

pub(in crate::vtx::ovmf_zygote) use run::run_bsp_worker;
