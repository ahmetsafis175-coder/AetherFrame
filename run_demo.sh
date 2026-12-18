#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3 -m aetherframe demo out/demo_30fps.mp4
python3 -m aetherframe interp out/demo_30fps.mp4 out/demo_60fps.mp4 --factor 2
