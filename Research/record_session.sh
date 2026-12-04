#!/usr/bin/env bash
set -eo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: record_session.sh <name>"
    exit 1
fi

RECORDINGS_DIR="$HOME/recordings"
BAG_PATH="$RECORDINGS_DIR/$1"

if [ -e "$BAG_PATH" ]; then
    echo "$BAG_PATH already exists. Pick a new name."
    exit 1
fi

source /opt/ros/jazzy/setup.bash

TOPICS=$(ros2 topic list)
if ! grep -qx "/scan" <<< "$TOPICS"; then
    echo "/scan is not being published."
    exit 1
fi

mkdir -p "$RECORDINGS_DIR"
echo "Recording /scan to $BAG_PATH. Press Ctrl+C to stop."
ros2 bag record -o "$BAG_PATH" /scan
