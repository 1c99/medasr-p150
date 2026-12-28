#!/bin/bash
# GATED. Run only after accepting Google's Health AI Developer Foundations terms for google/medasr with your own
# account (`hf auth login`). Downloads the files the port needs at the pinned revision, checks each against
# upstream.lock.json (size; git blob sha1 where the Hub publishes it; sha256 once recorded) and prints the sha256 of
# the large files, to be recorded in the lock. The KenLM language models (lm_6.*) are not fetched.
# Usage: dev/fetch_weights.sh <target folder>
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:?target folder}
rev=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['release']['revision'])" "$here/upstream.lock.json")
hf download google/medasr --revision "$rev" --local-dir "$dest" --exclude 'lm_6.*'
python3 "$here/dev/check_release_files.py" "$here/upstream.lock.json" "$dest"
