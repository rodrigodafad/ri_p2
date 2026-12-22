"""Gazebo with the arena and a TurtleBot 4 lite for each robot of the configuration.

Each robot has its own namespace (/seeker_0, /hider_0...) and its own TF tree in /<robot>/tf.
Unlike turtlebot4_gz_bringup, there is no docking station: it would be one more obstacle.

  ros2 launch escondite_ri sim_robots.launch.py
  ros2 launch escondite_ri sim_robots.launch.py world:=arena_9x9_cajas gui:=false
"""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from escondite_ri import match_config

FIRST_ROBOT_S = 3.0      # Gazebo needs this time to start
ROBOT_GAP_S = 5.0        # and it gets stuck if the robots are created at the same time


def launch_setup(context: LaunchContext) -> list:
    '''
    Build the launch once the value of the arguments is known.

    Parameters:
    ------------------
    context: context of the launch.

    Return:
    -----------
    List of launch actions.
    '''
    cfg = match_config.load_config(LaunchConfiguration('config').perform(context))
    world = LaunchConfiguration('world').perform(context) or cfg['scenario']['world']
    light = LaunchConfiguration('light').perform(context)

    gz_args = os.path.join(get_package_share_directory('escondite_ri'), 'worlds',
                           f'{world}.sdf') + ' -r -v 2'
    if LaunchConfiguration('gui').perform(context) == 'true':
        gz_args += ' --gui-config ' + os.path.join(
            get_package_share_directory('turtlebot4_gz_bringup'), 'gui', 'lite', 'gui.config')
    else:
        gz_args += ' -s --headless-rendering'

    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
            launch_arguments=[('gz_args', gz_args)]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='clock_bridge',
             output='screen', arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock']),
    ]
    for i, (name, _, x, y, yaw, _) in enumerate(match_config.list_robots(cfg)):
        # A process per robot, as explained in robot_tb4.launch.py
        robot = ExecuteProcess(output='screen', cmd=[
            'ros2', 'launch', 'escondite_ri', 'robot_tb4.launch.py', f'name:={name}',
            f'x:={x}', f'y:={y}', f'yaw:={yaw}', f'color:={cfg["robots"][name]["color"]}',
            f'world:={world}', f'light:={light}'])
        actions.append(TimerAction(period=FIRST_ROBOT_S + ROBOT_GAP_S * i, actions=[robot]))
    return actions


def generate_launch_description() -> LaunchDescription:
    '''
    Arguments of the launch and paths to the models of the TurtleBot 4.

    Parameters:
    ------------------
    None.

    Return:
    -----------
    Launch description.
    '''
    share = get_package_share_directory
    models = ':'.join([
        os.path.join(share('turtlebot4_gz_bringup'), 'worlds'),
        os.path.join(share('irobot_create_gz_bringup'), 'worlds'),
        str(Path(share('turtlebot4_description')).parent.resolve()),
        str(Path(share('irobot_create_description')).parent.resolve()),
    ])
    gui_plugins = ':'.join([
        os.path.join(share('turtlebot4_gz_gui_plugins'), 'lib'),
        os.path.join(share('irobot_create_gz_plugins'), 'lib'),
    ])
    return LaunchDescription([
        DeclareLaunchArgument(
            'config', default_value=os.path.join(share('escondite_ri'), 'config', 'match.yaml'),
            description='configuration of the match'),
        DeclareLaunchArgument('world', default_value='',
                              description='replaces scenario.world of the configuration'),
        DeclareLaunchArgument('gui', default_value='true',
                              description='false = Gazebo without window'),
        DeclareLaunchArgument('light', default_value='false',
                              description='true = robots without cliff/IR sensors nor camera'),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', models),
        SetEnvironmentVariable('GZ_GUI_PLUGIN_PATH', gui_plugins),
        SetEnvironmentVariable('GZ_IP', '127.0.0.1'),
        OpaqueFunction(function=launch_setup),
    ])
