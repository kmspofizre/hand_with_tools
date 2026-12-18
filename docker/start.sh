#!/bin/bash
set -eo pipefail
export HOME=/tmp/hand
mkdir -p "$HOME"
source /opt/ros/jazzy/setup.bash
export PATH="/opt/hand/bin:$PATH"
exec "$@"
