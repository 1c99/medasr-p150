#!/usr/bin/env bash
# The gate rows and the verdict, then the per-channel rows. One score folder for each device attempt.
#   dev/rs_score.sh <release> <corpus> <run folder> (<freeze> <commit> | --recheck) [<approval>]
set -eo pipefail
set -o noclobber
source "$(dirname "$0")/rs_lib.sh"
source "$RS_DEV/canonical.sh"
release=$1 corpus=$2 run=$3
shift 3
rs_commit score "$@"
shift "$RS_USED"
device=$(ls "$run/device" | sed -n 's/^attempt-\([0-9]*\)$/\1/p' | sort -n | tail -1)
[ -n "$device" ] || { echo "STOP: there is no device attempt" >&2; exit 3; }
# A log without its RC= line is a dead attempt only if the card's lock is free.
grep -q '^RC=' "$run/device/attempt-$device/run.log" 2> /dev/null || flock -n -E 75 "$HOME/.p150.lock" true ||
  { echo "STOP: the device attempt may still be running" >&2; exit 75; }
rs_attempt score "$run/score/device-$device" "${1:-}"
rs_run "" "" python "$RS_DEV/rs_score.py" "$release" "$corpus" "$run" "$RS_ATTEMPT" "${RS_CHECK[@]}"
cat "$RS_ATTEMPT/run.log"
exit "$RS_RC"
