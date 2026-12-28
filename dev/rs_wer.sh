#!/usr/bin/env bash
# The reported word error rate, after the written gate verdict.
#   dev/rs_wer.sh <release> <corpus> <run folder> (<freeze> <commit> | --recheck) [<approval>]
set -eo pipefail
set -o noclobber
source "$(dirname "$0")/rs_lib.sh"
source "$RS_DEV/canonical.sh"
release=$1 corpus=$2 run=$3
shift 3
rs_commit wer "$@"
shift "$RS_USED"
device=$(ls "$run/device" | sed -n 's/^attempt-\([0-9]*\)$/\1/p' | sort -n | tail -1)
[ -n "$device" ] || { echo "STOP: there is no device attempt" >&2; exit 3; }
rs_attempt wer "$run/wer/device-$device" "${1:-}"
rs_run "" "" python "$RS_DEV/rs_wer.py" "$release" "$corpus" "$run" "$RS_ATTEMPT" "${RS_CHECK[@]}"
cat "$RS_ATTEMPT/run.log"
exit "$RS_RC"
