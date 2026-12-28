#!/bin/bash
# Reproduces all tables in output/ (under a minute). Requires Python 3.10+ and the packages in requirements.txt.
set -e
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
for s in 0*.py; do echo "== $s"; python3 "$s"; done
