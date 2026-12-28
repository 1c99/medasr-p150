#!/usr/bin/env bash
# File checks and selection (docs/GATES_RS.md sections 1 and 2).
#   dev/rs_select.sh <corpus> <run folder> (<freeze> <commit> | --recheck) [<approval>]
set -eo pipefail
set -o noclobber
source "$(dirname "$0")/rs_lib.sh"
source "$RS_DEV/env.sh"
corpus=$1 run=$2
shift 2
rs_commit select "$@"
shift "$RS_USED"
rs_attempt select "$run/select" "${1:-}"
check=()
[ "${RS_CHECK[0]}" != --recheck ] || check=(--check)
rs_run "" "" python -m tt_medasr.rs_select "$corpus" "$RS_ATTEMPT" ${check[@]+"${check[@]}"}
exit "$RS_RC"
