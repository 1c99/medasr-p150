# Sourced by the step scripts dev/rs_*.sh of docs/GATES_RS.md section 9, after `set -eo pipefail` and
# `set -o noclobber`. No step retries, and none deletes anything.
#
#   bash dev/rs_<step>.sh <arguments of the step> (<freeze commit> <commit of this step> | --recheck) [<approval>]
RS_DEV=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# rs_lock <lock file> <script> <arguments>: run the script again under the lock. Exit 75: busy, nothing ran.
rs_lock() {
  [ -z "${RS_LOCKED:-}" ] || return 0
  local lock=$1
  shift
  RS_LOCKED=1 exec flock -n -E 75 "$lock" bash "$@"
}

# rs_commit <step> <freeze> <commit> | --recheck: sets RS_CHECK (the options of the python step) and RS_COMMIT.
rs_commit() {
  local step=$1
  shift
  if [ "$1" = --recheck ]; then RS_CHECK=(--recheck); RS_USED=1; else RS_CHECK=(--freeze "$1" --at "$2"); RS_USED=2; fi
  RS_COMMIT=$(python "$RS_DEV/rs_common.py" check "$step" "${RS_CHECK[@]}") || { echo "$RS_COMMIT" >&2; exit 3; }
}

# rs_attempt <step> <step folder> [<approval>]: sets RS_ATTEMPT to a new attempt folder, and RS_STEP.
rs_attempt() {
  RS_STEP=$1
  RS_ATTEMPT=$(python "$RS_DEV/rs_common.py" new "$1" "$2" "$RS_COMMIT" ${3:+"$3"}) || { echo "$RS_ATTEMPT" >&2; exit 3; }
}

# Inside a memory scope: run the command, then keep the scope's own count of memory kills, whatever its status was.
RS_IN_SCOPE='"${@:2}"; rc=$?; cat "/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/memory.events" > "$1"; exit $rc'

# rs_run <time limit or ""> <MemoryMax or ""> <command>: the work of the attempt in RS_ATTEMPT. Its status is the
# last line of run.log, as RC=<status>; the host's record of the scope is host.log. Sets RS_RC.
rs_run() {
  local limit=$1 mem=$2 rc=0 unit="medasr-rs-$$-$(date +%s)" wrap=(nice -n 10) timer=()
  shift 2
  [ -z "$limit" ] || wrap+=(timeout -k 60 "$limit")
  [ -z "$mem" ] || wrap=(systemd-run --user --scope --quiet --unit="$unit" -p "MemoryMax=$mem"
    bash -c "$RS_IN_SCOPE" _ "$RS_ATTEMPT/memory_events.txt" "${wrap[@]}")
  if /usr/bin/time --version > /dev/null 2>&1; then timer=(/usr/bin/time -v -o "$RS_ATTEMPT/time.txt"); fi  # GNU time
  { date; uptime; } > "$RS_ATTEMPT/host_load_start.txt"
  : > "$RS_ATTEMPT/run.log"
  "${wrap[@]}" ${timer[@]+"${timer[@]}"} "$@" >> "$RS_ATTEMPT/run.log" 2>&1 || rc=$?
  if [ -n "$mem" ]; then
    sleep "${RS_JOURNAL_WAIT:-2}"
    journalctl --user --no-pager -u "$unit.scope" > "$RS_ATTEMPT/host.log" 2>&1 || true
    cat "$RS_ATTEMPT/memory_events.txt" >> "$RS_ATTEMPT/host.log" 2>/dev/null || true
  fi
  echo "RC=$rc" >> "$RS_ATTEMPT/run.log"
  { date; uptime; } > "$RS_ATTEMPT/host_load_end.txt"
  RS_RC=$rc
  echo "$RS_ATTEMPT RC=$rc"
}

# After an infrastructure fault the card is reset, inside the held lock, only to free it.
rs_reset_after_fault() {
  if [ "$(python "$RS_DEV/rs_common.py" fault "$RS_STEP" "$RS_ATTEMPT")" = infrastructure ]; then
    timeout 120 tt-smi -r 0 > "$RS_ATTEMPT/reset.log" 2>&1 || true
  fi
}
