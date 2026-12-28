#!/usr/bin/env bash
# Upstream's own pipeline on the gate's recordings, the error split and the reading sheet (docs/RS_UPSTREAM.md). Three
# steps, each at nice 10 with 4 threads in its own 8 GiB scope, with its log in <out>/log-<step>/. Nothing retries.
# The third step, the reading sheet, runs only where dev/rs_read20.py is present; the public tree does not ship it.
#   dev/rs_upstream.sh <release> <corpus> <gate run folder> <out folder>
set -eo pipefail
set -o noclobber
umask 077
[ $# = 4 ] || { echo "usage: rs_upstream.sh <release> <corpus> <gate run folder> <out folder>" >&2; exit 2; }
release=$1 corpus=$2 run=$3 out=$4
for folder in "$release" "$corpus" "$run"; do
  [ -d "$folder" ] || { echo "STOP: missing input: $folder" >&2; exit 3; }
done
source "$(dirname "$0")/rs_lib.sh"
source "$RS_DEV/canonical.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$(dirname "$out")"
mkdir "$out" || { echo "STOP: the output folder exists" >&2; exit 3; }

# step <name> <time limit> <python arguments>: the log holds counts only, so it is shown.
step() {
  local name=$1 limit=$2
  shift 2
  RS_ATTEMPT=$out/log-$name
  mkdir "$RS_ATTEMPT"
  rs_run "$limit" 8G python "$@"
  cat "$RS_ATTEMPT/run.log"
  [ "$RS_RC" = 0 ] || exit "$RS_RC"
}
step run 4h "$RS_DEV/rs_upstream.py" run "$release" "$corpus" "$out"
step score 1h "$RS_DEV/rs_upstream.py" score "$release" "$corpus" "$run" "$out"
if [ -f "$RS_DEV/rs_read20.py" ]; then
  step sheet 30m "$RS_DEV/rs_read20.py" sheet "$release" "$corpus" "$run" "$out"
fi
