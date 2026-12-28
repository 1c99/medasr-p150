#!/bin/bash
# The host test environment (.venv, git-ignored): torch 2.11.0 and transformers 5.12.1 as in the test PC's tt-metal
# environment, Python 3.12, ruff as in the other ports.
# Usage: dev/host_env.sh <python3.12>
set -euo pipefail
cd "$(dirname "$0")/.."
py=${1:?python3.12 interpreter}
uv venv -q -p "$py" .venv
uv pip install -q -p .venv/bin/python torch==2.11.0 transformers==5.12.1 numpy==1.26.4 safetensors pytest ruff==0.17.7
