#!/bin/bash
set -eu
wine cmd.exe /c ver
wine 'C:\windows\syswow64\cmd.exe' /c ver
if [[ ${CRANOS_TEST_D3D:-0} == 1 ]]; then
    exec wine /d3dcheck.exe
fi
exec wine winecfg.exe
