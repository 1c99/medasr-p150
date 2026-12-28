#!/usr/bin/env bash
# The device speed step, after the score, under the card's lock.
#   dev/rs_speed.sh <release> <corpus> <run folder> (<freeze> <commit> | --recheck) [<approval>]
set -eo pipefail
set -o noclobber
source "$(dirname "$0")/rs_lib.sh"
rs_lock "$HOME/.p150.lock" "$0" "$@"
source "$RS_DEV/env.sh"
release=$1 corpus=$2 run=$3
shift 3
rs_commit speed "$@"
shift "$RS_USED"
rs_attempt speed "$run/speed" "${1:-}"
rs_run 30m 12G python "$RS_DEV/rs_speed.py" "$release" "$corpus" "$run" "$RS_ATTEMPT" "${RS_CHECK[@]}"
rs_reset_after_fault
state=$(python "$RS_DEV/rs_common.py" state speed "$RS_ATTEMPT")
if [ "$state" != complete ]; then
  echo "STOPPED: the speed figure of this attempt does not count; log in $RS_ATTEMPT/run.log"
  exit "$((RS_RC ? RS_RC : 3))"
fi
cat "$RS_ATTEMPT/run.log"
