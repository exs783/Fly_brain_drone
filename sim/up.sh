#!/usr/bin/env bash
# Host: (re)start a sim container (gz + PX4 SITL + sim server inside). Usage: sim/up.sh [instance=1]
# Instance N -> container fb-sim (N=1) or fb-simN, host port 5554+N (frames/setpoints), gz partition simN so parallel
# instances do not see each other's topics (gz discovery is multicast). FB_GROUND_START=1 sim/up.sh: stay on the ground until a
# client sends the takeoff command (run_episodes --mission).
set -e
cd "$(dirname "$0")/.."
N=${1:-1}
NAME=$([ "$N" = 1 ] && echo fb-sim || echo "fb-sim$N")
PORT=$((5554 + N))
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" -e GZ_PARTITION="sim$N" -e FB_SIM_PORT=5555 -e FB_GROUND_START="${FB_GROUND_START:-}" -v "$PWD":/work -p "$PORT":5555 flybrain-sim bash -c \
  'bash sim/sitl.sh > /tmp/px4.log 2>&1 & until grep -q "Ready for takeoff" /tmp/px4.log 2>/dev/null; do sleep 1; done; exec python3 -m sim.server' >/dev/null
echo "container $NAME started, host port $PORT; logs: docker logs -f $NAME"
