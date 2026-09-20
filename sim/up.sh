#!/usr/bin/env bash
# Host: (re)start the sim container (gz + PX4 SITL) and the sim server inside it. Frames/setpoints on localhost:5555.
set -e
cd "$(dirname "$0")/.."
docker rm -f fb-sim >/dev/null 2>&1 || true
docker run -d --name fb-sim -v "$PWD":/work -p 5555:5555 flybrain-sim bash -c \
  'bash sim/sitl.sh > /tmp/px4.log 2>&1 & until grep -q "Ready for takeoff" /tmp/px4.log 2>/dev/null; do sleep 1; done; exec python3 -m sim.server' >/dev/null
echo "container fb-sim started; follow with: docker logs -f fb-sim  (px4 log: docker exec fb-sim tail -f /tmp/px4.log)"
