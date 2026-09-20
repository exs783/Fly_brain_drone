# PX4 SITL + Gazebo Harmonic, headless (arm64 or amd64). Stack code is bind-mounted, not baked in.
FROM ubuntu:22.04
ARG DEBIAN_FRONTEND=noninteractive
ARG PX4_TAG=v1.15.4

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl wget gnupg lsb-release git sudo build-essential cmake ninja-build ccache \
      python3 python3-pip python3-venv python3-dev \
      libgl1-mesa-dri libegl1 libegl-mesa0 xvfb \
 && rm -rf /var/lib/apt/lists/*

RUN wget -q https://packages.osrfoundation.org/gazebo.gpg -O /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable jammy main" \
      > /etc/apt/sources.list.d/gazebo-stable.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends gz-harmonic python3-gz-transport13 python3-gz-msgs10 \
 && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch ${PX4_TAG} --recursive --shallow-submodules \
      https://github.com/PX4/PX4-Autopilot.git /opt/PX4-Autopilot
# shallow clone has no NuttX tags; px_update_git_header.py only reads them if this .git exists (SITL doesn't use NuttX)
RUN rm -f /opt/PX4-Autopilot/platforms/nuttx/NuttX/nuttx/.git
RUN cd /opt/PX4-Autopilot && bash Tools/setup/ubuntu.sh --no-nuttx --no-sim-tools \
 && rm -rf /var/lib/apt/lists/*
ENV CMAKE_BUILD_PARALLEL_LEVEL=4
RUN cd /opt/PX4-Autopilot && make px4_sitl_default
# sim server deps (system python 3.10 keeps the gz bindings; encoder stays on the host)
# system gz msgs are old protobuf gencode; pip's protobuf (pulled in by mavsdk) rejects it unless pure-python
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
RUN pip3 install --no-cache-dir "mavsdk<4" numpy  # mavsdk 4 renames the gRPC wrapper to mavsdk-grpc pyyaml jsonschema
WORKDIR /work
