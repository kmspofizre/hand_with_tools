#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
compose_one_dock() {
    HAND_PORT="${HAND_ONE_PORT:-6091}" docker compose -p hand-one-dock -f compose.yaml -f compose.one-dock.yaml "$@"
}
case "${1:-up}" in
    up) compose_one_dock up -d --build --wait workspace ;;
    down) compose_one_dock down ;;
    check)
        profile="${2:-nominal}"
        case "$profile" in nominal|resistance) ;; *) echo 'expected nominal or resistance' >&2; exit 64 ;; esac
        compose_one_dock up -d --build --wait workspace
        mkdir -p out
        stage=$(mktemp -d ./out/.single-XXXXXXXX)
        dest=$(compose_one_dock exec -T workspace mktemp -d /tmp/single-XXXXXXXX)
        status=0
        compose_one_dock exec -T workspace /opt/physics/bin/python -B one_dock.py --profile "$profile" --out "$dest" || status=$?
        compose_one_dock exec -T workspace tar -C "$dest" -cf - one_dock | tar -C "$stage" -xf -
        if [[ "$status" != 0 ]]; then
            echo "Checks failed. Evidence in $stage, viewer unchanged." >&2
            exit "$status"
        fi
        if [[ -d out/one_dock ]]; then mv out/one_dock "$stage/previous"; fi
        mv "$stage/one_dock" out/one_dock
        compose_one_dock restart workspace
        echo 'Report: out/one_dock/report.json' ;;
    *) echo "Usage: $0 [up|down|check [nominal|resistance]]" >&2; exit 64 ;;
esac
