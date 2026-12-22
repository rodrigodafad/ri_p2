# Image of the project: ROS 2 Jazzy, Gazebo Harmonic, simulated TurtleBot 4, Nav2 and RViz2.
FROM osrf/ros:jazzy-desktop-full

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      # Gazebo Harmonic and its bridges with ROS 2
      ros-jazzy-ros-gz \
      # TurtleBot 4: simulation, navigation and RViz2 views
      ros-jazzy-turtlebot4-simulator \
      ros-jazzy-turtlebot4-navigation \
      ros-jazzy-turtlebot4-desktop \
      # Mapping and navigation
      ros-jazzy-slam-toolbox \
      ros-jazzy-navigation2 \
      ros-jazzy-nav2-bringup \
      # Tools to inspect the system and to drive the robot by hand
      ros-jazzy-rqt-graph \
      ros-jazzy-rqt-tf-tree \
      ros-jazzy-tf2-tools \
      ros-jazzy-teleop-twist-keyboard \
      # To build the workspace and run the tests
      python3-colcon-common-extensions \
      python3-pytest \
      sudo nano \
    && rm -rf /var/lib/apt/lists/*

# User with UID 1000, so that the files of the shared folder belong to the user of the host
RUN (userdel -r ubuntu 2>/dev/null || true) \
    && useradd -m -s /bin/bash -u 1000 developer \
    && echo "developer ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/developer \
    && echo "source /opt/ros/jazzy/setup.bash" >> /home/developer/.bashrc \
    && echo "[ -f ~/ros2_ws/install/setup.bash ] && source ~/ros2_ws/install/setup.bash" >> /home/developer/.bashrc

# Gazebo Transport only through the local interface: its multicast fails with some Wi-Fi networks
ENV GZ_IP=127.0.0.1

USER developer
WORKDIR /home/developer/ros2_ws
CMD ["bash"]
