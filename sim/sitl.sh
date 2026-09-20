#!/usr/bin/env bash
# Inside the flybrain-sim container: headless Gazebo world + PX4 SITL x500 with mono camera.
# MAVLink for offboard: udp :14540. Camera: gz topic /camera (640x480, ~100 deg, 30 Hz).
set -e
PX4=/opt/PX4-Autopilot
. $PX4/build/px4_sitl_default/rootfs/gz_env.sh
export GZ_SIM_RESOURCE_PATH=/work/sim/models:$GZ_SIM_RESOURCE_PATH  # our lighter mono_cam wins
WORLD=${WORLD:-food}
gz sim -r -s --headless-rendering /work/sim/worlds/$WORLD.sdf > /tmp/gz.log 2>&1 &
until gz topic -l 2>/dev/null | grep -q "^/world/$WORLD/clock"; do sleep 1; done  # ponytail: no timeout, ctrl-C if gz died (see /tmp/gz.log)
cd $PX4/build/px4_sitl_default/rootfs
PX4_GZ_STANDALONE=1 PX4_GZ_WORLD=$WORLD PX4_SYS_AUTOSTART=4010 PX4_SIM_MODEL=gz_x500_mono_cam \
  exec ../bin/px4 -d ../etc
