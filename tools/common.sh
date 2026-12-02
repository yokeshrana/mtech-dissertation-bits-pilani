# Shared settings for every <technique>/run.sh (sourced, not run on its own).
#
# Optional environment variables:
#   DATASETS  datasets to run         default "banking77 clinc150"
#   CONFIG    configuration file       default configs/config.yaml
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
DATASETS="${DATASETS:-banking77 clinc150}"
CONFIG="${CONFIG:-configs/config.yaml}"
HERE="$(cd "$(dirname "$0")" && pwd)"      # the technique folder of the run.sh that sourced this file

step() { echo; echo "=== $* ==="; }
py() { python "$HERE/$1" "${@:2}"; }      # py <script in this technique> <args>
