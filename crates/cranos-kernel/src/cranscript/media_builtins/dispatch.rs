use alloc::string::String;

use cranos_runtime::cranscript::{SystemsExecCtx, Val};

use super::{audio, canvas, network, system};

pub(in crate::cranscript) fn call_media(
    name: &str,
    args: &[Val],
    ctx: &mut SystemsExecCtx,
) -> Option<Result<Val, String>> {
    canvas::call(name, args, ctx)
        .or_else(|| audio::call(name, args))
        .or_else(|| system::call(name, args, ctx))
        .or_else(|| network::call(name, args))
}
