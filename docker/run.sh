#!/usr/bin/env bash
# Opens a terminal in the container of the project, creating it the first time. For another
# terminal, run ./docker/run.sh again. The container is kept when it stops.
# With arguments, runs that command instead of the terminal: ./docker/run.sh <command>
set -euo pipefail
IMAGE="${IMAGE:-pyl:jazzy}"
NAME="${NAME:-pyl}"
WS="$(cd "$(dirname "$0")/.." && pwd)/ros2_ws"

xhost +local:docker >/dev/null 2>&1 || true   # lets Gazebo and RViz2 open windows

if ! docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  # Without the video and render groups, Gazebo cannot use the GPU (the LiDAR and the camera
  # need it) and crashes at startup
  GPU=(--group-add video)
  RENDER_GID="$(getent group render | cut -d: -f3 || true)"
  [ -n "$RENDER_GID" ] && GPU+=(--group-add "$RENDER_GID")
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU+=(--gpus all --env NVIDIA_DRIVER_CAPABILITIES=all
          --env __NV_PRIME_RENDER_OFFLOAD=1 --env __GLX_VENDOR_LIBRARY_NAME=nvidia)
    # Without this file, EGL does not find the NVIDIA driver inside the container
    EGL_NVIDIA=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
    [ -f "$EGL_NVIDIA" ] && GPU+=(--volume "$EGL_NVIDIA:$EGL_NVIDIA:ro")
  fi
  mkdir -p "$WS/src"
  docker create -it --name "$NAME" --user developer \
    --network host --ipc host --pid host \
    --env DISPLAY="${DISPLAY:-:0}" --env QT_X11_NO_MITSHM=1 \
    --volume /tmp/.X11-unix:/tmp/.X11-unix:rw \
    --volume "$WS":/home/developer/ros2_ws:rw \
    --device /dev/dri "${GPU[@]}" \
    "$IMAGE" bash >/dev/null
fi

docker start "$NAME" >/dev/null
[ "$#" -gt 0 ] || set -- bash
TTY=(-i)
[ -t 0 ] && TTY+=(-t)
exec docker exec "${TTY[@]}" --env DISPLAY="${DISPLAY:-:0}" "$NAME" "$@"
