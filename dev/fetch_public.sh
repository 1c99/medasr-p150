#!/bin/bash
# The public, ungated sources of upstream.lock.json into the git-ignored refs/: the Google-Health/medasr repository
# at the pinned commit and the paper. No weights.
set -euo pipefail
cd "$(dirname "$0")/.."
commit=ad843cb81b3e610e1868ed38f7230a70b66ed7e8
mkdir -p refs/paper
[ -d refs/medasr ] || git clone -q https://github.com/Google-Health/medasr refs/medasr
git -C refs/medasr checkout -q "$commit"
curl -sSfL -o refs/paper/medasr_2605.16555.pdf https://arxiv.org/pdf/2605.16555v1
shasum -a 256 refs/paper/medasr_2605.16555.pdf
