#!/usr/bin/env bash
# One-time setup, inside an ACTIVATED Python 3.10-3.12 environment (venv or conda):
#   requirements.txt, then hloc (editable, with submodules) and the pinned LightGlue
#   commit LiDAR-HLoc uses. Not needed if you use LiDAR-HLoc's vps_all env.
set -euo pipefail
cd "$(dirname "$0")"

python - <<'PY'
import sys
v = sys.version_info[:2]
if not ((3, 10) <= v <= (3, 12)):
    sys.exit(f"!! this is Python {v[0]}.{v[1]} ({sys.executable}).\n"
             "   insta360_mapper needs Python 3.10, 3.11 or 3.12 (open3d has no wheels for newer).\n"
             "   e.g.  brew install python@3.12 && python3.12 -m venv .venv && source .venv/bin/activate\n"
             "   or    conda env create -f environment.yml && conda activate insta360_mapper")
print(f"Python {v[0]}.{v[1]} ok ({sys.executable})")
PY

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
mkdir -p third_party
HLOC_URL=https://github.com/cvg/Hierarchical-Localization.git
HLOC_DIR=third_party/Hierarchical-Localization
if [[ ! -d $HLOC_DIR/hloc ]]; then
    rm -rf "$HLOC_DIR"
    if ! git clone --recursive "$HLOC_URL" "$HLOC_DIR"; then
        # some disks (exFAT/NTFS/NAS mounts) refuse the chmod git needs: clone into $HOME instead
        rm -rf "$HLOC_DIR"
        HLOC_DIR="$HOME/src/Hierarchical-Localization"
        echo "!! git cannot clone on this disk -- using $HLOC_DIR"
        [[ -d $HLOC_DIR/hloc ]] || { rm -rf "$HLOC_DIR"; mkdir -p "$(dirname "$HLOC_DIR")"; git clone --recursive "$HLOC_URL" "$HLOC_DIR"; }
    fi
fi
python -m pip install -e "$HLOC_DIR"
# after hloc: hloc pulls the latest LightGlue as a dependency; the pinned commit must win
python -m pip install "lightglue @ git+https://github.com/cvg/LightGlue@eb42fee2d71449efb0aa5c10549752b5d75384d8"
# dense cloud (Linux + NVIDIA): the CUDA build of pycolmap -- same module, same version, adds
# PatchMatch stereo. Auto when nvidia-smi is found; force with GPU=1, skip with GPU=0.
if [[ "${GPU:-auto}" == 1 || ( "${GPU:-auto}" == auto && "$(uname)" == Linux && -x "$(command -v nvidia-smi)" ) ]]; then
    PV=$(python -c "import pycolmap; print(pycolmap.__version__)")
    # both packages install the same 'pycolmap' module folder: remove the CPU one, then
    # (re)install the CUDA one with --force-reinstall so its files are really there
    python -m pip uninstall -y pycolmap
    python -m pip install "pycolmap-cuda12==${PV}" || python -m pip install "pycolmap-cuda12>=4.1,<5"
    python -m pip install --force-reinstall --no-deps "pycolmap-cuda12==$(python -m pip show pycolmap-cuda12 | awk '/^Version/{print $2}')"
fi
python -c "import torch, hloc, lightglue, pycolmap, open3d, cv2, rosbags, telemetry_parser, imageio_ffmpeg, onnxruntime; print('ok | torch cuda:', torch.cuda.is_available(), '| pycolmap', pycolmap.__version__, '| pycolmap cuda (dense cloud):', getattr(pycolmap, 'has_cuda', False))"
