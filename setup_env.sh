#!/usr/bin/env bash
# ============================================================================
#  BME26 — Neural-Behavior Association Decoder
#  Conda Environment Setup Script for Unix / macOS / WSL
# ============================================================================
#  Usage:
#    bash setup_env.sh              — create/update environment
#    bash setup_env.sh --help       — show this message
#    bash setup_env.sh --recreate   — delete and recreate environment
#    bash setup_env.sh --python=3.11 — specify Python version (default 3.11)
# ============================================================================

set -euo pipefail

ENV_NAME="bme26"
PYTHON_VERSION="3.11"
RECREATE=0

# ---- Parse arguments ---------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h)        cat <<HELP

  BME26 — Conda Environment Setup Script

  Usage:
      bash setup_env.sh                    Create/update environment
      bash setup_env.sh --recreate         Delete and recreate from scratch
      bash setup_env.sh --python=3.12      Use Python 3.12 (default: 3.11)
      bash setup_env.sh --help             Show this message

  What this script does:
    1. Creates a conda environment named '$ENV_NAME'
    2. Installs Python and core compiler tools
    3. Installs all dependencies from requirements.txt
    4. Installs the decoder package in editable mode
    5. Verifies that the package imports correctly

HELP
            exit 0 ;;
        --recreate|-r)    RECREATE=1 ;;
        --python=*)       PYTHON_VERSION="${1#*=}" ;;
        --python)         shift; PYTHON_VERSION="$1" ;;
        *)                echo "Unknown option: $1"; exit 1 ;;
    esac
    shift
done

echo "============================================================================"
echo " BME26 — Environment Setup"
echo "============================================================================"
echo ""
echo "  Environment name:    $ENV_NAME"
echo "  Python version:      $PYTHON_VERSION"
echo "  Recreate if exists:  $RECREATE"
echo ""

# ---- Check conda -------------------------------------------------------------
if ! command -v conda &>/dev/null; then
    echo "[ERROR] conda not found in PATH."
    echo ""
    echo "Please install Miniconda or Anaconda first:"
    echo "  https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi
echo "[OK] conda found: $(conda --version)"
echo "     Base: $(conda info --base)"

# ---- Check if environment exists ---------------------------------------------
if conda env list | grep -q "^${ENV_NAME} "; then
    if [[ $RECREATE -eq 1 ]]; then
        echo "[INFO] Removing existing environment '$ENV_NAME' ..."
        conda env remove -n "$ENV_NAME" -y
    else
        echo "[INFO] Environment '$ENV_NAME' already exists."
        echo "       Use --recreate to rebuild it."
        exit 0
    fi
fi

# ---- Create conda environment ------------------------------------------------
echo "[STEP 1/5] Creating conda environment '$ENV_NAME' with Python $PYTHON_VERSION ..."
conda create -n "$ENV_NAME" python="$PYTHON_VERSION" -y
echo "[OK] Environment created."

# ---- Activate environment ----------------------------------------------------
echo "[STEP 2/5] Activating environment ..."
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
echo "[OK] Activated."

# ---- Upgrade pip -------------------------------------------------------------
echo "[STEP 3/5] Upgrading pip ..."
python -m pip install --upgrade pip -q
echo "[OK] pip upgraded."

# ---- Install dependencies ----------------------------------------------------
echo "[STEP 4/5] Installing project dependencies ..."
echo ""
if [[ -f requirements.txt ]]; then
    echo "Installing from requirements.txt ..."
    pip install -r requirements.txt || echo "[WARNING] Some dependencies in requirements.txt may have failed."
else
    echo "[INFO] requirements.txt not found."
fi

# ---- Install package in development mode -------------------------------------
echo ""
echo "Installing package in development mode ..."
pip install -e .
echo "[OK] Package installed."

# ---- Verify installation -----------------------------------------------------
echo "[STEP 5/5] Verifying installation ..."
echo ""
python -c "import decoder; print('  decoder version:', decoder.__version__); print('  import OK')"
echo ""
echo "============================================================================"
echo "  Setup complete!"
echo "============================================================================"
echo ""
echo "  To activate the environment, run:"
echo "      conda activate $ENV_NAME"
echo ""
echo "  To run tests:"
echo "      pytest decoder/tests/ -v"
echo ""
echo "  To run the demo pipeline:"
echo "      PYTHONPATH=. python decoder/examples/run_pipeline.py"
echo ""
echo "  To launch the notebook tutorial:"
echo "      jupyter notebook decoder/notebooks/01_full_pipeline_demo.ipynb"
echo ""