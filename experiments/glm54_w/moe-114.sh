#!/usr/bin/env bash
# Run the light, weight-free check first, then each supported P13 treatment.
set -euo pipefail
case "${1:-pr2-moe}" in
    p13|p14|p15|p15-pair|pr2-moe) ;;
    *) echo "Usage: bash $0 [p13|p14|pr2-moe|p15|p15-pair]" >&2; exit 1 ;;
esac
exec bash "$(dirname "$0")/ablate.sh" "${1:-pr2-moe}" Server-A-4 6.1.48.114 1
