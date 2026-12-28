#!/usr/bin/env bash
# The CPU references under the host's RAM lock, then, only after exit 0, their manifest.
#   dev/rs_refs.sh <release> <corpus> <run folder> (<freeze> <commit> | --recheck) [<approval>]
set -eo pipefail
set -o noclobber
source "$(dirname "$0")/rs_lib.sh"
rs_lock "$HOME/.ram.lock" "$0" "$@"
source "$RS_DEV/canonical.sh"
release=$1 corpus=$2 run=$3
shift 3
rs_commit refs "$@"
shift "$RS_USED"
rs_attempt refs "$run/refs" "${1:-}"
rs_run 2h 16G python "$RS_DEV/rs_refs.py" run "$release" "$corpus" "$RS_ATTEMPT" "${RS_CHECK[@]}"
if [ "$RS_RC" = 0 ]; then
  python "$RS_DEV/rs_refs.py" manifest "$RS_ATTEMPT" > "$RS_ATTEMPT/manifest.log" 2>&1
fi
exit "$RS_RC"
