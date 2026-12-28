#!/usr/bin/env bash
# The device run under the card's lock.
#   dev/rs_device.sh <release> <corpus> <run folder> (<freeze> <commit> | --recheck) [<approval>]
set -eo pipefail
set -o noclobber
source "$(dirname "$0")/rs_lib.sh"
rs_lock "$HOME/.p150.lock" "$0" "$@"
source "$RS_DEV/env.sh"
release=$1 corpus=$2 run=$3
shift 3
rs_commit device "$@"
shift "$RS_USED"
rs_attempt device "$run/device" "${1:-}"
rs_run 30m 12G python "$RS_DEV/rs_device.py" "$release" "$corpus" "$RS_ATTEMPT" "${RS_CHECK[@]}"
rs_reset_after_fault
exit "$RS_RC"
