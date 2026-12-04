#!/usr/bin/env bash
# =============================================================================
# setup_gpu_wsl.sh — Tạo môi trường Python dùng GPU NVIDIA trong WSL2 (Ubuntu 22.04)
#                    cho dự án DL-COL.
#
#   1. Kiểm tra WSL2, GPU (nvidia-smi) và Python 3.11
#   2. Tạo virtualenv tại ~/venvs/dl-col-gpu (trên ổ Linux của WSL => chạy nhanh)
#   3. Cài requirements-gpu.txt (TensorFlow + CUDA/cuDNN dạng gói pip,
#      KHÔNG cần cài CUDA Toolkit thủ công)
#   4. Thêm LD_LIBRARY_PATH trỏ tới thư viện CUDA vào script activate của venv
#   5. Đăng ký Jupyter kernel "Python (DL-COL GPU - WSL2)"
#   6. Chạy scripts/check_env.py --require-gpu
#
# Cách dùng (trong terminal Ubuntu):
#   cd /mnt/e/DL-COL
#   bash scripts/setup_gpu_wsl.sh               # tạo mới hoặc cập nhật
#   bash scripts/setup_gpu_wsl.sh --recreate    # xoá venv cũ và tạo lại
#   bash scripts/setup_gpu_wsl.sh --help
#
# Tuỳ chọn khác: --no-kernel (không đăng ký kernel), --skip-check (bỏ qua kiểm tra)
# Biến môi trường: PYTHON_BIN (mặc định python3.11), VENV_DIR (mặc định
#   ~/venvs/dl-col-gpu), KERNEL_NAME, KERNEL_DISPLAY_NAME
# =============================================================================
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.11}"
VENV_DIR="${VENV_DIR:-$HOME/venvs/dl-col-gpu}"
KERNEL_NAME="${KERNEL_NAME:-dl-col-gpu}"
KERNEL_DISPLAY_NAME="${KERNEL_DISPLAY_NAME:-Python (DL-COL GPU - WSL2)}"
RECREATE=0
NO_KERNEL=0
SKIP_CHECK=0

usage() { sed -n '3,24p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --recreate)   RECREATE=1 ;;
        --no-kernel)  NO_KERNEL=1 ;;
        --skip-check) SKIP_CHECK=1 ;;
        -h|--help)    usage; exit 0 ;;
        *) echo "Tham số không hợp lệ: $1" >&2; usage; exit 2 ;;
    esac
    shift
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[CẢNH BÁO]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[LỖI]\033[0m %s\n' "$*" >&2; exit 1; }

# --- 1. Kiểm tra hệ thống ------------------------------------------------------
step "Kiểm tra hệ thống"
if grep -qi microsoft /proc/version 2>/dev/null; then
    echo "  WSL2        : OK"
else
    warn "Không phát hiện WSL. Script vẫn chạy được trên Ubuntu thường nếu đã cài driver NVIDIA."
fi

OS_NAME="$(. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-?}")" || OS_NAME="?"
OS_VERSION="$(. /etc/os-release 2>/dev/null && echo "${VERSION_ID:-?}")" || OS_VERSION="?"
echo "  Hệ điều hành: $OS_NAME"
[[ "$OS_VERSION" == "22.04" ]] || warn "Script được kiểm thử trên Ubuntu 22.04 (máy này: $OS_VERSION)."

NVSMI="$(command -v nvidia-smi || true)"
if [[ -z "$NVSMI" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then
    NVSMI=/usr/lib/wsl/lib/nvidia-smi
fi
if [[ -z "$NVSMI" ]] || ! "$NVSMI" -L >/dev/null 2>&1; then
    die "Không truy cập được GPU NVIDIA (nvidia-smi lỗi).
  - Cài/cập nhật driver NVIDIA trên WINDOWS (Game Ready/Studio đều được).
  - Trong PowerShell chạy: wsl --update ; wsl --shutdown  rồi mở lại Ubuntu.
  - KHÔNG cài driver NVIDIA cho Linux bên trong WSL."
fi
"$NVSMI" --query-gpu=name,driver_version,memory.total --format=csv,noheader | sed 's/^/  GPU         : /'

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    die "Không tìm thấy $PYTHON_BIN. Cài Python 3.11 bằng:
    sudo apt update && sudo apt install -y software-properties-common
    sudo add-apt-repository -y ppa:deadsnakes/ppa
    sudo apt update && sudo apt install -y python3.11 python3.11-venv python3.11-dev
  Hoặc dùng Python 3.10 có sẵn của Ubuntu 22.04:
    PYTHON_BIN=python3.10 bash scripts/setup_gpu_wsl.sh"
fi
if ! "$PYTHON_BIN" -c 'import venv, ensurepip' >/dev/null 2>&1; then
    die "Python thiếu module venv. Cài bằng: sudo apt install -y ${PYTHON_BIN}-venv"
fi
echo "  Python      : $("$PYTHON_BIN" --version 2>&1) ($(command -v "$PYTHON_BIN"))"

case "$VENV_DIR" in
    /mnt/*) warn "VENV_DIR đang ở ổ Windows ($VENV_DIR) => import rất chậm. Nên đặt trong ~ (ổ Linux)." ;;
esac

# --- 2. Tạo / dùng lại virtualenv ---------------------------------------------
if [[ $RECREATE -eq 1 && -d "$VENV_DIR" ]]; then
    step "Xoá môi trường cũ: $VENV_DIR"
    rm -rf "$VENV_DIR"
fi

if [[ -x "$VENV_DIR/bin/python" ]]; then
    want="$("$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    have="$("$VENV_DIR/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    [[ "$want" == "$have" ]] || die "Môi trường $VENV_DIR đang dùng Python $have (khác $want). Chạy lại với --recreate."
    step "Dùng lại môi trường có sẵn: $VENV_DIR"
else
    step "Tạo virtualenv: $VENV_DIR"
    mkdir -p "$(dirname "$VENV_DIR")"
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
VPY="$VENV_DIR/bin/python"

# --- 3. Cài thư viện -----------------------------------------------------------
step "Nâng cấp pip / setuptools / wheel"
"$VPY" -m pip install --upgrade pip setuptools wheel

step "Cài thư viện từ requirements-gpu.txt (lần đầu tải ~3 GB, có thể mất 5-15 phút)"
"$VPY" -m pip install -r "$PROJECT_ROOT/requirements-gpu.txt"

# --- 4. LD_LIBRARY_PATH cho thư viện CUDA (pip nvidia-*) -----------------------
# TensorFlow bản pip không tự tìm thấy một số thư viện CUDA (vd. libcusolver.so.11)
# => báo "Cannot dlopen some GPU libraries" và chạy CPU. Cách khắc phục: đưa các thư mục
# site-packages/nvidia/*/lib vào LD_LIBRARY_PATH mỗi khi kích hoạt venv.
step "Cấu hình LD_LIBRARY_PATH trong $VENV_DIR/bin/activate"
"$VPY" - "$VENV_DIR/bin/activate" <<'PY'
import re
import sys

path = sys.argv[1]
START = "# >>> DL-COL: CUDA libs >>>"
END = "# <<< DL-COL: CUDA libs <<<"

RESTORE = f"""    {START}
    if [ -n "${{_DLCOL_OLD_LD_LIBRARY_PATH+x}}" ] ; then
        if [ "$_DLCOL_OLD_LD_LIBRARY_PATH" = "__unset__" ] ; then
            unset LD_LIBRARY_PATH
        else
            LD_LIBRARY_PATH="$_DLCOL_OLD_LD_LIBRARY_PATH"
            export LD_LIBRARY_PATH
        fi
        unset _DLCOL_OLD_LD_LIBRARY_PATH
    fi
    {END}
"""

SETUP = f"""
{START}
# Thêm thư viện CUDA/cuDNN (cài bằng pip, gói nvidia-*) vào LD_LIBRARY_PATH để
# TensorFlow tìm thấy GPU. 'deactivate' sẽ khôi phục giá trị cũ.
_dlcol_nv_libs=""
for _dlcol_dir in "$VIRTUAL_ENV"/lib/python3*/site-packages/nvidia/*/lib ; do
    if [ -d "$_dlcol_dir" ] ; then
        _dlcol_nv_libs="${{_dlcol_nv_libs:+$_dlcol_nv_libs:}}$_dlcol_dir"
    fi
done
if [ -n "$_dlcol_nv_libs" ] ; then
    _DLCOL_OLD_LD_LIBRARY_PATH="${{LD_LIBRARY_PATH-__unset__}}"
    LD_LIBRARY_PATH="$_dlcol_nv_libs${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
    export LD_LIBRARY_PATH
fi
unset _dlcol_nv_libs _dlcol_dir
{END}
"""

with open(path, encoding="utf-8") as file:
    text = file.read()

# Xoá các khối cũ (nếu chạy lại script) để không bị lặp.
block = re.compile(r"[ \t]*" + re.escape(START) + r".*?" + re.escape(END) + r"\n?", re.S)
text = block.sub("", text).rstrip("\n") + "\n"

anchor = "deactivate () {\n"
if anchor not in text:
    sys.exit(f"Không tìm thấy '{anchor.strip()}' trong {path}: không thể vá activate.")
text = text.replace(anchor, anchor + RESTORE, 1) + SETUP

with open(path, "w", encoding="utf-8") as file:
    file.write(text)
print(f"  Đã cập nhật {path}")
PY

NV_LIBS="$("$VPY" - <<'PY'
import glob
import os

import nvidia  # namespace package chứa các gói nvidia-*-cu12

dirs = []
for base in nvidia.__path__:
    dirs += sorted(d for d in glob.glob(os.path.join(base, "*", "lib")) if os.path.isdir(d))
print(":".join(dirs))
PY
)"

# --- 5. Jupyter kernel ----------------------------------------------------------
if [[ $NO_KERNEL -eq 0 ]]; then
    step "Đăng ký Jupyter kernel: $KERNEL_DISPLAY_NAME"
    # Kernel không đi qua 'activate' nên phải ghi LD_LIBRARY_PATH thẳng vào kernel.json.
    "$VPY" -m ipykernel install --user \
        --name "$KERNEL_NAME" \
        --display-name "$KERNEL_DISPLAY_NAME" \
        --env LD_LIBRARY_PATH "$NV_LIBS"
fi

# --- 6. Kiểm tra ----------------------------------------------------------------
if [[ $SKIP_CHECK -eq 0 ]]; then
    step "Kiểm tra môi trường (yêu cầu thấy GPU)"
    set +u
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    set -u
    python "$PROJECT_ROOT/scripts/check_env.py" --require-gpu
fi

printf '\n\033[1;32mHOÀN TẤT.\033[0m Kích hoạt môi trường GPU bằng:\n'
echo "    source $VENV_DIR/bin/activate"
echo "Jupyter/VS Code: chọn kernel '$KERNEL_DISPLAY_NAME'"
