#!/usr/bin/env bash
# Stops everything launched in the container (Gazebo, launch files and ROS 2 nodes) and removes
# the shared memory files that FastDDS leaves behind: with them, the next launches fail with
# "open_and_lock_file failed".
pkill -INT -f '[r]os2 launch'
for _ in $(seq 20); do pgrep -f '[r]os-args|[g]z sim' >/dev/null || break; sleep 1; done
pkill -9 -f '[g]z sim'; pkill -9 -f '[r]os-args'; pkill -9 -f '[r]os2 launch'
timeout 5 ros2 daemon stop >/dev/null 2>&1 || pkill -9 -f "[r]os2cli.daemon"
sleep 1
rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null
true
