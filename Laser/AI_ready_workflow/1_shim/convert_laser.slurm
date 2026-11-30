#!/usr/bin/env bash
#SBATCH --account=m3239
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=laser-shim
#SBATCH --output=laser-shim-%j.out
#SBATCH --error=laser-shim-%j.err

set -euo pipefail
LASER_SHIM_DIR="${LASER_SHIM_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
LASER_DATA_ROOT="${LASER_DATA_ROOT:-/global/cfs/cdirs/m3239/2026_FES-AmSC/data/laser}"
LASER_BP_OUT_DIR="${LASER_BP_OUT_DIR:-$LASER_DATA_ROOT/bp_output}"
LASER_CONDA_ENV="${LASER_CONDA_ENV:-IFE_AmSC}"
if [[ ! -f "$LASER_SHIM_DIR/convert_laser.py" ]]; then
    echo "Set LASER_SHIM_DIR to the folder containing convert_laser.py" >&2
    exit 1
fi
module load python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$LASER_CONDA_ENV"
if [[ -n "${LASER_RUN_MANIFEST:-}" ]]; then
    # One logical run (all overflow segments) per Slurm array task.
    python - "$LASER_RUN_MANIFEST" "$LASER_SHIM_DIR" "$LASER_BP_OUT_DIR" "$@" <<'PY'
import json, os, subprocess, sys
from pathlib import Path
manifest, code_dir, output_dir, *extra = sys.argv[1:]
plan = json.loads(Path(manifest).read_text())
run = plan["runs"][int(os.environ["SLURM_ARRAY_TASK_ID"])]
command = [sys.executable, "-u", str(Path(code_dir) / "convert_laser.py"),
           *run["sourceFiles"], "--out-dir", output_dir, "--skip-existing", *extra]
raise SystemExit(subprocess.run(command).returncode)
PY
    exit $?
fi
python "$LASER_SHIM_DIR/convert_laser.py" "$LASER_DATA_ROOT" \
    --out-dir "$LASER_BP_OUT_DIR" --skip-existing "$@"
