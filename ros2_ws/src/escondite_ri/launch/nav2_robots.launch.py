"""Localization (AMCL or ground_truth) and Nav2 for all the robots of the configuration.

sim_robots.launch.py must be already running.

  ros2 launch escondite_ri nav2_robots.launch.py
  ros2 launch escondite_ri nav2_robots.launch.py localization:=amcl world:=arena_9x9_cajas
  ros2 launch escondite_ri nav2_robots.launch.py rviz:=seeker_0
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from escondite_ri import match_config

ROBOT_GAP_S = 15.0       # if they start at the same time, the lifecycle services time out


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
    localization = (LaunchConfiguration('localization').perform(context)
                    or cfg['localization']['mode'])
    rviz = LaunchConfiguration('rviz').perform(context)

    actions = []
    for i, (name, _, x, y, yaw, _) in enumerate(match_config.list_robots(cfg)):
        # A process per robot, so that they do not share the 'namespace' configuration
        robot = ExecuteProcess(output='screen', cmd=[
            'ros2', 'launch', 'escondite_ri', 'nav2_robot.launch.py', f'name:={name}',
            f'x:={x}', f'y:={y}', f'yaw:={yaw}', f'world:={world}',
            f'localization:={localization}'])
        actions.append(TimerAction(period=ROBOT_GAP_S * i, actions=[robot]))
    if rviz:
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('turtlebot4_viz'), 'launch',
                'view_navigation.launch.py')),
            launch_arguments=[('namespace', '/' + rviz), ('use_sim_time', 'true')]))
    return actions


def generate_launch_description() -> LaunchDescription:
    '''
    Arguments of the launch.

    Parameters:
    ------------------
    None.

    Return:
    -----------
    Launch description.
    '''
    config = os.path.join(get_package_share_directory('escondite_ri'), 'config', 'match.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=config,
                              description='configuration of the match'),
        DeclareLaunchArgument('world', default_value='',
                              description='replaces scenario.world of the configuration'),
        DeclareLaunchArgument('localization', default_value='',
                              description='amcl | ground_truth (replaces the configuration)'),
        DeclareLaunchArgument('rviz', default_value='',
                              description='robot to show in RViz2 (empty = without RViz2)'),
        OpaqueFunction(function=launch_setup),
    ])
