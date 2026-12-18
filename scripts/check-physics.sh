#!/bin/bash
# Run both E trials by default. Pass nominal or resistance for just one.
set -euo pipefail
cd "$(dirname "$0")/.."
for trial in "$@"; do
    case "$trial" in
        nominal|resistance) ;;
        *) echo "Usage: $0 [nominal] [resistance]" >&2; exit 64 ;;
    esac
done

docker compose up -d --build workspace
workspace_exec() {
    docker compose exec -T workspace "$@"
}
# Validate a whole new run before replacing any of the viewer's live files.
mkdir -p out
stage=$(mktemp -d ./out/.physics-XXXXXXXX)
incomplete() {
    echo "Simulation output unavailable or corrupt. Previous results unchanged." >&2
    echo "Diagnostics: $PWD/${stage#./}" >&2
    exit 1
}

# The mount is read-only. Work in a fresh container directory.
temp=$(workspace_exec mktemp -d /tmp/physics-XXXXXXXX 2>"$stage/physics-run.log") || incomplete
dest="$temp/run"
status=0
workspace_exec /opt/physics/bin/python -B repeat.py --out "$dest" "$@" 2>&1 \
    | tee -a "$stage/physics-run.log" || status=$?

# Stream across tmpfs, which Docker Desktop's archive API may not expose.
if ! workspace_exec tar -C "$dest" -cf - . | tar -C "$stage" -xf -; then
    incomplete
fi
# A physical stop is publishable. Missing, mixed or unreadable recordings are not.
# Use the actual replay loader, including its SHA-256 checks, and forbid fallback.
if ! workspace_exec env HAND_RESULTS="$dest" /opt/physics/bin/python -B - "$@" 2>>"$stage/physics-run.log" <<'PYTHON'
import sys
from hand import replay

expected = set(sys.argv[1:] or replay.FINAL)
if replay.report_folder() != replay.OUT or set(replay.available()) != expected:
    sys.exit("Missing report or recording for a requested trial")
for name in expected:
    run = replay.Replay(name)
    if not run.stages:
        sys.exit(f"Empty playback timeline for {name}")
    run.sample(0)
    run.sample(run.duration)
PYTHON
then
    incomplete
fi
for file in "$stage"/*; do
    [[ "$file" == "$stage/report.json" ]] || mv "$file" ./out/
done
mv "$stage/report.json" ./out/
rmdir "$stage"

# The viewer loads measurements at startup. Restart when all files are present.
docker compose restart workspace
echo "Report: out/report.json"
exit "$status"
