#!/usr/bin/env bash
# Builds the standalone offline Mesa NAK SPIR-V -> NVIDIA SPH + SASS compiler
# (`cranos-nak-compile`) without LLVM, libclc, or Vulkan ICD dependencies.
set -euo pipefail

MESA_VER="${MESA_VER:-26.0.1}"
WORK_DIR="${WORK_DIR:-$HOME/develop/tools/mesa-nak}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MESA_DIR="$WORK_DIR/mesa"

mkdir -p "$WORK_DIR"
if [ ! -d "$MESA_DIR" ]; then
    TAR="$WORK_DIR/mesa-${MESA_VER}.tar.xz"
    if [ ! -f "$TAR" ]; then
        curl -fL "https://archive.mesa3d.org/mesa-${MESA_VER}.tar.xz" -o "$TAR"
    fi
    tar -xf "$TAR" -C "$WORK_DIR"
    mv "$WORK_DIR/mesa-${MESA_VER}" "$MESA_DIR"
fi

# Drop NVK OpenCL requirement so libnak builds cleanly without LLVM or libclc.
python3 - "$MESA_DIR" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
top = root / "meson.build"
txt = top.read_text()
txt = txt.replace("with_nouveau_vk or ", "").replace(" or with_nouveau_vk", "")
top.write_text(txt)

nv = root / "src/nouveau/meson.build"
ntxt = nv.read_text()
ntxt = ntxt.replace("\n  subdir('vulkan')\n", "\n  # subdir('vulkan')\n")
nv.write_text(ntxt)

cm = root / "src/nouveau/compiler/meson.build"
ctxt = cm.read_text()
if "cranos-nak-compile" not in ctxt:
    ctxt += (
        "\nexecutable('cranos-nak-compile', files('cranos_nak_compile.c'), "
        "include_directories : [inc_include, inc_src], "
        "dependencies : [dep_m, dep_thread, idep_nak, idep_vtn, idep_nir, idep_mesautil])\n"
    )
    cm.write_text(ctxt)
PY

cp "$SCRIPT_DIR/cranos_nak_compile.c" "$MESA_DIR/src/nouveau/compiler/cranos_nak_compile.c"
command -v cbindgen >/dev/null || cargo install --locked cbindgen

cd "$MESA_DIR"
if [ ! -f build/build.ninja ]; then
    meson setup build --wrap-mode=default \
        -Dvulkan-drivers=nouveau -Dgallium-drivers= -Dplatforms= \
        -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false \
        -Dllvm=disabled -Dlibunwind=disabled -Dvalgrind=disabled \
        -Dbuildtype=release
fi
ninja -C build src/nouveau/compiler/cranos-nak-compile
ls -lh "$MESA_DIR/build/src/nouveau/compiler/cranos-nak-compile"
