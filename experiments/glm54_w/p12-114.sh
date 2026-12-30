#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/ablate.sh" p12 Server-A-4 6.1.48.114 1
