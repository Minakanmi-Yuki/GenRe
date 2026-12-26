#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENV_NAME="genre"
PYTHON_VERSION="3.11"
CUDA_MODE="auto"
SKIP_CONDA_CREATE=0
FORCE_TORCH=0
SKIP_CHECK=0

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_env.sh [OPTIONS]

Hardware-adaptive Conda environment installer for GenRe
(training + official/l1_fast evaluation across GE-HGN and 18 baseline scorers).

Options:
  --env-name <name>               Conda environment name (default: genre)
  --python <3.10|3.11|3.12>       Python version for Conda env (default: 3.11)
  --cuda <auto|cu121|cu124|cu128|cpu>
                                  PyTorch compute backend (default: auto)
  --skip-conda-create             Install into the currently active Python/Conda env
  --force-torch                   Reinstall torch + torchvision even if already present
  --skip-check                    Skip final `genre check --device auto` verification
  -h, --help                      Show this help message and exit

Examples:
  bash scripts/setup_env.sh
  bash scripts/setup_env.sh --env-name genre --python 3.11 --cuda auto
  bash scripts/setup_env.sh --cuda cu124 --env-name genre_a100
  bash scripts/setup_env.sh --skip-conda-create --cuda cpu
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-name)
            [[ $# -ge 2 ]] || { echo "[ERROR] --env-name requires a value." >&2; exit 2; }
            ENV_NAME="$2"
            shift 2
            ;;
        --python)
            [[ $# -ge 2 ]] || { echo "[ERROR] --python requires a value." >&2; exit 2; }
            PYTHON_VERSION="$2"
            shift 2
            ;;
        --cuda)
            [[ $# -ge 2 ]] || { echo "[ERROR] --cuda requires a value." >&2; exit 2; }
            CUDA_MODE="$2"
            shift 2
            ;;
        --skip-conda-create)
            SKIP_CONDA_CREATE=1
            shift
            ;;
        --force-torch)
            FORCE_TORCH=1
            shift
            ;;
        --skip-check)
            SKIP_CHECK=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$PYTHON_VERSION" in
    3.10|3.11|3.12) ;;
    *)
        echo "[ERROR] Unsupported --python '${PYTHON_VERSION}'. Expected one of: 3.10, 3.11, 3.12." >&2
        exit 2
        ;;
esac

case "$CUDA_MODE" in
    auto|cu121|cu124|cu128|cpu) ;;
    *)
        echo "[ERROR] Unsupported --cuda '${CUDA_MODE}'. Expected one of: auto, cu121, cu124, cu128, cpu." >&2
        exit 2
        ;;
esac

ver_to_int() {
    local ver="$1"
    local major minor
    IFS='.' read -r major minor _ <<< "$ver"
    echo $(( 10#${major:-0} * 100 + 10#${minor:-0} ))
}

detect_cuda_backend() {
    if [[ "$CUDA_MODE" != "auto" ]]; then
        echo "$CUDA_MODE"
        return 0
    fi

    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "[setup_env] nvidia-smi not found -> selecting CPU PyTorch backend." >&2
        echo "cpu"
        return 0
    fi

    local compute_cap gpu_name driver_cuda
    compute_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
    if [[ -z "$compute_cap" || ! "$compute_cap" =~ ^[0-9]+\.[0-9]+$ ]]; then
        echo "[setup_env] No NVIDIA GPU detected via nvidia-smi -> selecting CPU PyTorch backend." >&2
        echo "cpu"
        return 0
    fi

    gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true)"
    driver_cuda="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version:[[:space:]]*[0-9]+\.[0-9]+' | head -n1 | grep -oE '[0-9]+\.[0-9]+' || true)"
    if [[ -z "$driver_cuda" ]]; then
        echo "[ERROR] Detected GPU '${gpu_name}' (compute_cap=${compute_cap}), but could not parse driver CUDA version." >&2
        echo "        Override explicitly with --cuda <cu121|cu124|cu128|cpu>." >&2
        return 1
    fi

    local cc_int cuda_int
    cc_int="$(ver_to_int "$compute_cap")"
    cuda_int="$(ver_to_int "$driver_cuda")"
    echo "[setup_env] Detected GPU: ${gpu_name} (compute_cap=${compute_cap}, driver CUDA=${driver_cuda})" >&2

    if (( cc_int >= 1000 )); then
        if (( cuda_int < 1208 )); then
            echo "[ERROR] Blackwell GPU '${gpu_name}' (compute_cap=${compute_cap}) requires PyTorch cu128+ and driver CUDA >= 12.8 (detected ${driver_cuda})." >&2
            echo "        Upgrade the NVIDIA driver or re-run with --cuda cpu." >&2
            return 1
        fi
        echo "cu128"
        return 0
    fi

    if (( cuda_int >= 1204 )); then
        echo "cu124"
        return 0
    elif (( cuda_int >= 1201 )); then
        echo "cu121"
        return 0
    fi

    echo "[ERROR] Detected driver CUDA ${driver_cuda} (< 12.1) for GPU '${gpu_name}'." >&2
    echo "        Upgrade the NVIDIA driver or pass --cuda <cu121|cu124|cu128|cpu>." >&2
    return 1
}

CUDA_BACKEND="$(detect_cuda_backend)"
TORCH_INDEX_URL="https://download.pytorch.org/whl/${CUDA_BACKEND}"
echo "[setup_env] Selected PyTorch backend: ${CUDA_BACKEND} (${TORCH_INDEX_URL})"

run_in_env() {
    if [[ "$SKIP_CONDA_CREATE" -eq 1 ]]; then
        "$@"
    else
        conda run --no-capture-output -n "$ENV_NAME" "$@"
    fi
}

# Step 1: Create or update Conda environment
if [[ "$SKIP_CONDA_CREATE" -eq 0 ]]; then
    if ! command -v conda >/dev/null 2>&1; then
        echo "[ERROR] 'conda' not found in PATH. Install Miniconda/Miniforge or pass --skip-conda-create." >&2
        exit 1
    fi
    if conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -Fxq "$ENV_NAME"; then
        echo "[setup_env] Step 1/7: Updating existing Conda environment '${ENV_NAME}' (python=${PYTHON_VERSION})..."
        conda install -y -n "$ENV_NAME" -c conda-forge \
            "python=${PYTHON_VERSION}" "pip>=23.1" git "cython>=3.0" "setuptools>=68" wheel
    else
        echo "[setup_env] Step 1/7: Creating Conda environment '${ENV_NAME}' (python=${PYTHON_VERSION})..."
        if [[ "$PYTHON_VERSION" == "3.11" && -f "${REPO_ROOT}/environment.yml" ]]; then
            conda env create -n "$ENV_NAME" -f "${REPO_ROOT}/environment.yml"
        else
            conda create -y -n "$ENV_NAME" -c conda-forge \
                "python=${PYTHON_VERSION}" "pip>=23.1" git "cython>=3.0" "setuptools>=68" wheel
        fi
    fi
else
    echo "[setup_env] Step 1/7: --skip-conda-create set; using active Python: $(command -v python || command -v python3)"
fi

# Step 2: Ensure a C++ compiler is available for building grasp-nms
echo "[setup_env] Step 2/7: Checking C/C++ compiler for grasp-nms..."
if ! run_in_env bash -c 'command -v g++ >/dev/null 2>&1 || command -v c++ >/dev/null 2>&1 || ([[ -n "${CXX:-}" ]] && command -v "${CXX}" >/dev/null 2>&1)'; then
    if [[ "$SKIP_CONDA_CREATE" -eq 0 ]]; then
        echo "[setup_env] Installing conda-forge cxx-compiler into '${ENV_NAME}'..."
        conda install -y -n "$ENV_NAME" -c conda-forge cxx-compiler
    elif [[ -n "${CONDA_PREFIX:-}" ]] && command -v conda >/dev/null 2>&1; then
        echo "[setup_env] Installing conda-forge cxx-compiler into '${CONDA_PREFIX}'..."
        conda install -y -p "${CONDA_PREFIX}" -c conda-forge cxx-compiler
    else
        echo "[ERROR] No C++ compiler found in PATH; install g++ or conda-forge cxx-compiler." >&2
        exit 1
    fi
fi

# Step 3: Install PyTorch + torchvision matching host compute backend
echo "[setup_env] Step 3/7: Checking PyTorch + torchvision..."
TORCH_PRESENT=0
TORCH_NEEDS_REPLACE=0
if [[ "$FORCE_TORCH" -eq 0 ]]; then
    if [[ "$CUDA_BACKEND" == "cpu" ]]; then
        if run_in_env python -c "import torch, torchvision; print(f'[setup_env] Keeping existing torch {torch.__version__} (cuda={torch.version.cuda}), torchvision {torchvision.__version__}')" 2>/dev/null; then
            TORCH_PRESENT=1
        fi
    else
        MIN_TORCH_CUDA="12.1"
        case "$CUDA_BACKEND" in
            cu128) MIN_TORCH_CUDA="12.8" ;;
            cu130) MIN_TORCH_CUDA="13.0" ;;
            cu124) MIN_TORCH_CUDA="12.4" ;;
            cu121) MIN_TORCH_CUDA="12.1" ;;
        esac
        if run_in_env python -c "import sys, torch, torchvision; v = torch.version.cuda; parse = lambda s: tuple(int(p) for p in s.split('.')[:2]); ok = v is not None and parse(v) >= parse('${MIN_TORCH_CUDA}'); print(f'[setup_env] Keeping existing CUDA torch {torch.__version__} (cuda={v}), torchvision {torchvision.__version__}') if ok else sys.exit(1)" 2>/dev/null; then
            TORCH_PRESENT=1
        else
            if run_in_env python -c "import torch" 2>/dev/null; then
                TORCH_NEEDS_REPLACE=1
            fi
            echo "[setup_env] Existing PyTorch is missing, CPU-only, or older than CUDA ${MIN_TORCH_CUDA}; installing ${CUDA_BACKEND} build..."
        fi
    fi
fi
if [[ "$TORCH_PRESENT" -eq 0 ]]; then
    echo "[setup_env] Installing torch + torchvision from ${TORCH_INDEX_URL}..."
    if [[ "$FORCE_TORCH" -eq 1 || "$TORCH_NEEDS_REPLACE" -eq 1 ]]; then
        run_in_env python -m pip install --upgrade --force-reinstall torch torchvision --index-url "${TORCH_INDEX_URL}"
    else
        run_in_env python -m pip install torch torchvision --index-url "${TORCH_INDEX_URL}"
    fi
fi

# Step 4: Install editable GenRe without creating duplicate OpenCV packages
echo "[setup_env] Step 4/7: Installing editable GenRe package..."
if run_in_env python -c "import cv2; print(f'[setup_env] Keeping existing cv2 {cv2.__version__}')" 2>/dev/null; then
    run_in_env python -m pip install -e "${REPO_ROOT}[fast,hub,eval,dev]"
else
    run_in_env python -m pip install -e "${REPO_ROOT}[all]"
fi

# Step 5: Build & install grasp-nms without PEP-517 isolation
echo "[setup_env] Step 5/7: Building & installing grasp-nms (--no-build-isolation)..."
if ! run_in_env python -c "import Cython, setuptools, wheel" 2>/dev/null; then
    run_in_env python -m pip install "cython>=3.0" "setuptools>=68" wheel
fi
run_in_env python -m pip install --no-build-isolation "grasp-nms>=1.0.2"

# Step 6: Install autolab_core and graspnetAPI@eb57dd2 with --no-deps to avoid broken PyPI deps
echo "[setup_env] Step 6/7: Installing autolab_core and graspnetAPI@eb57dd2 (--no-deps)..."
run_in_env python -m pip install --no-deps "autolab_core>=1.1.1"
run_in_env python -m pip install --no-deps "git+https://github.com/graspnet/graspnetAPI.git@eb57dd2"

# Step 7: Verify installation with `genre check`
if [[ "$SKIP_CHECK" -eq 0 ]]; then
    CHECK_DEVICE="cpu"
    if [[ "$CUDA_BACKEND" != "cpu" ]]; then
        CHECK_DEVICE="cuda"
    fi
    echo "[setup_env] Step 7/7: Running genre check --device ${CHECK_DEVICE}..."
    run_in_env genre check --device "${CHECK_DEVICE}"
else
    echo "[setup_env] Step 7/7: Skipping genre check (--skip-check)."
fi

if [[ "$SKIP_CONDA_CREATE" -eq 0 ]]; then
    echo "[setup_env] Done! Activate your environment with: conda activate ${ENV_NAME}"
else
    echo "[setup_env] Done!"
fi
