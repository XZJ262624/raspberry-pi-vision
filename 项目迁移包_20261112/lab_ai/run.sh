#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
exec .venv/bin/python vision_lab.py "$@"
