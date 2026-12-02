# Shared settings for every <technique>/run.sh (sourced, not run on its own).
#
# Optional environment variables:
#   DATASETS  datasets to run                         default "banking77 clinc150"
#   CONFIG    configuration file                       default configs/config.yaml
#   BUDGETS   label budgets (02, 05, 06)               default "50 100 250 500 1000 3000"
#   N_POOL    labelling pool for the budgets (02, 05, 06) default 3000
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
DATASETS="${DATASETS:-banking77 clinc150}"
CONFIG="${CONFIG:-configs/config.yaml}"
BUDGETS="${BUDGETS:-50 100 250 500 1000 3000}"
N_POOL="${N_POOL:-3000}"
HERE="$(cd "$(dirname "$0")" && pwd)"      # the technique folder of the run.sh that sourced this file

LOG_DIR="$HERE/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run_$(date +%Y%m%d_%H%M%S)_$$.log"
log_count=0
while IFS= read -r old_log; do
  log_count=$((log_count + 1))
  if (( log_count > 9 )); then rm -f "$old_log"; fi
done < <(find "$LOG_DIR" -type f -name 'run_*.log' -print | sort -r)
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to $LOG_FILE (retaining the 10 most recent runs)"

step() { echo; echo "=== $* ==="; }
py() { python "$HERE/$1" "${@:2}"; }      # py <script in this technique> <args>
