#!/usr/bin/env bash
# Builds the image of the project. Usage: ./docker/build.sh
set -euo pipefail
IMAGE="${IMAGE:-pyl:jazzy}"
docker build -t "$IMAGE" "$(dirname "$0")"
docker run --rm "$IMAGE" bash -c "source /opt/ros/jazzy/setup.bash && \
  ros2 pkg list | grep -E '^(ros_gz_bridge|slam_toolbox|nav2_bringup|turtlebot4_gz_bringup)$'"
echo "Image $IMAGE ready. To enter: ./docker/run.sh"
