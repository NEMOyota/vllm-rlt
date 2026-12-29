#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/ablate.sh" p10 Server-A-3 6.1.48.113 1
