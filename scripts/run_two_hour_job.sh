#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$HOME/research/genxsec"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"

export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_DEFAULT_TIMEOUT=40
export PIP_RETRIES=5
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=3
export NUMEXPR_NUM_THREADS=3

trap 'rc=$?; echo; echo "JOB EXIT CODE: $rc"; echo "FINISHED UTC: $(date -u -Is)"' EXIT

echo "STARTED UTC: $(date -u -Is)"
echo "RESEARCH ROOT: $ROOT"
echo "TIME LIMIT: 2 HOURS MAXIMUM"
echo "NO SUDO / NO SYSTEM PACKAGE CHANGES"

echo
echo "========== SYSTEM PREFLIGHT =========="
cat /etc/os-release | head -6
python3 --version
free -h
df -h "$HOME"

if [ "$(id -u)" -eq 0 ]; then
    echo "BLOCKED: run this job as bijoy, not root."
    exit 10
fi

if [ ! -d /home/bijoy/datasets/CIC-IDS-2017/MachineLearningCSV ]; then
    echo "BLOCKED: CIC dataset directory missing."
    exit 11
fi

echo
echo "========== CREATE ISOLATED PYTHON ENVIRONMENT =========="

if [ ! -x "$PY" ]; then
    python3 -m venv "$VENV"
fi

"$PY" --version
"$PY" -m pip install --no-cache-dir --only-binary=:all: \
    --upgrade pip setuptools wheel

echo
echo "========== INSTALL CURRENT RESEARCH LIBRARIES =========="

"$PY" -m pip install --no-cache-dir --only-binary=:all: \
    --prefer-binary \
    "numpy==2.5.4" \
    "pandas==3.1.1" \
    scipy \
    "scikit-learn==1.9.1" \
    "xgboost==3.4.1" \
    "shap==0.54.1" \
    "imbalanced-learn==0.14.2" \
    matplotlib seaborn pyarrow joblib psutil tqdm \
    scapy dpkt pytest ipykernel

echo
echo "========== INSTALL PYTORCH CPU BUILD =========="

if "$PY" -m pip install --no-cache-dir --only-binary=:all: \
    --prefer-binary \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    "torch==2.15.0+cpu"; then
    echo "PYTORCH CPU INSTALL: PASS"
else
    echo "PYTORCH CPU INSTALL: BLOCKED - see pip error above"
fi

echo
echo "========== DEPENDENCY CONSISTENCY =========="
"$PY" -m pip check || echo "WARNING: pip check reported dependency conflicts"

echo
echo "========== LIBRARY SMOKE TEST =========="
"$PY" "$ROOT/scripts/library_smoke_test.py"

echo
echo "========== FULL STREAMING CIC DATASET AUDIT =========="
"$PY" "$ROOT/scripts/dataset_preflight.py" "$ROOT/reports"

echo
echo "========== OFFLINE NETWORK TRAFFIC SIMULATION =========="
"$PY" "$ROOT/scripts/offline_simulation.py" "$ROOT/outputs/offline_simulation"

echo
echo "========== OPTIONAL ZEEK PCAP VALIDATION =========="

ZEEK=""
if command -v zeek >/dev/null 2>&1; then
    ZEEK="$(command -v zeek)"
elif [ -x /opt/zeek/bin/zeek ]; then
    ZEEK="/opt/zeek/bin/zeek"
fi

if [ -n "$ZEEK" ]; then
    mkdir -p "$ROOT/outputs/offline_simulation/zeek"
    (
      cd "$ROOT/outputs/offline_simulation/zeek"
      timeout 90s "$ZEEK" -C -r \
        "$ROOT/outputs/offline_simulation/offline_lab_simulation.pcap"
    ) || echo "ZEEK VALIDATION BLOCKED; see output"
else
    echo "Zeek executable not installed; skipped."
fi

echo
echo "========== FREEZE EXACT ENVIRONMENT =========="
"$PY" -m pip freeze --all \
    > "$ROOT/reports/requirements-freeze.txt"

"$PY" -m pip list --format=json \
    > "$ROOT/reports/installed-packages.json"

echo
echo "========== FINAL RESEARCH WORKSPACE =========="
du -sh "$ROOT" "$ROOT/outputs" "$ROOT/reports"
find "$ROOT/reports" "$ROOT/outputs" -maxdepth 2 -type f \
    -printf '%s bytes | %p\n' | sort

echo
echo "ALL SCHEDULED PREFLIGHT TASKS FINISHED."
