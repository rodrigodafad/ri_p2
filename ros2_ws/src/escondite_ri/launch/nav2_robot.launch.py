"""Localization and Nav2 of ONE robot in its namespace (called by nav2_robots.launch.py).

  localization:=amcl          map_server + AMCL, starting from the initial pose of the robot
  localization:=ground_truth  map_server + gt_localization_node (exact map -> odom)

Then it starts Nav2 with config/nav2_<role>.yaml, which offers /<name>/navigate_to_pose.

  ros2 launch escondite_ri nav2_robot.launch.py name:=seeker_0 x:=-0.8 localization:=amcl
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, SetLaunchConfiguration, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace

from escondite_ri import match_config

# If configure/activate is asked for as soon as a node is born, its answer may be lost
LOCALIZATION_ACTIVATION_S = 4.0
NAV2_DELAY_S = 10.0              # Nav2 starts when there is a map and map -> odom
NAV2_ACTIVATION_S = 5.0

# Maximum cost of the role_layer. With 80, the seeker got stuck next to the boxes: the layer
# hid the gradient of the inflation and brushing a corner cost the same as passing at 20 cm
MAX_COST = {'seeker': 40, 'hider': 80}

# The same ones and in the same order as nav2_bringup/launch/navigation_launch.py (Jazzy)
NAV2_NODES = ['controller_server', 'smoother_server', 'planner_server', 'route_server',
              'behavior_server', 'velocity_smoother', 'collision_monitor', 'bt_navigator',
              'waypoint_follower', 'docking_server']
TF = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
ARGUMENTS = ('name', 'x', 'y', 'yaw', 'world', 'localization')


def activator(node_names: list[str], delay: float) -> TimerAction:
    '''
    Node that activates other nodes. It replaces nav2_lifecycle_manager, which waits forever
    if an answer is lost (see activate_lifecycle_node.py).

    Parameters:
    ------------------
    node_names: lifecycle nodes to activate.
    delay: seconds to wait before starting.

    Return:
    -----------
    Launch action.
    '''
    return TimerAction(period=delay, actions=[Node(
        package='escondite_ri', executable='activate_lifecycle_node', output='screen',
        name=f'activate_{node_names[0]}', parameters=[{'node_names': node_names}])])


def map_server(name: str, yaml_path: str, topic: str) -> Node:
    '''
    Node that publishes a map.

    Parameters:
    ------------------
    name: name of the node.
    yaml_path: path to the map .yaml.
    topic: topic to publish it in.

    Return:
    -----------
    Launch action.
    '''
    return Node(package='nav2_map_server', executable='map_server', name=name, output='screen',
                remappings=TF, parameters=[{'use_sim_time': True, 'yaml_filename': yaml_path,
                                            'topic_name': topic}])


def localization_nodes(args: dict[str, str]) -> list:
    '''
    Map of the robot, with AMCL or the perfect localization.

    Parameters:
    ------------------
    args: arguments of the launch.

    Return:
    -----------
    List of launch actions.
    '''
    pkg = get_package_share_directory('escondite_ri')
    maps = os.path.join(pkg, 'maps')
    nodes = [map_server('map_server', os.path.join(maps, f'{args["world"]}.yaml'), 'map')]
    if args['localization'] == 'ground_truth':
        nodes.append(Node(package='escondite_ri', executable='gt_localization_node',
                          output='screen', remappings=TF,
                          parameters=[{'use_sim_time': True}]))
        return [*nodes, activator(['map_server'], LOCALIZATION_ACTIVATION_S)]

    with open(os.path.join(pkg, 'config', 'localization.yaml')) as f:
        amcl = yaml.safe_load(f)['amcl']['ros__parameters']
    initial_pose = {f'initial_pose.{k}': float(args[k]) for k in ('x', 'y', 'yaw')}
    # AMCL uses another map, which only has the outline of the boxes
    nodes.append(map_server('map_server_amcl', os.path.join(maps, f'{args["world"]}_amcl.yaml'),
                            amcl['map_topic']))
    nodes.append(Node(package='nav2_amcl', executable='amcl', name='amcl', output='screen',
                      remappings=TF, parameters=[amcl, initial_pose, {'use_sim_time': True}]))
    return [*nodes, activator(['map_server', 'map_server_amcl', 'amcl'],
                              LOCALIZATION_ACTIVATION_S)]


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
    args = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    name, role = args['name'], match_config.role_of(args['name'])
    pkg = get_package_share_directory('escondite_ri')

    role_costmap = Node(
        package='escondite_ri', executable='role_costmap_node', output='screen',
        parameters=[{'role': role, 'max_cost': MAX_COST[role],
                     'map': os.path.join(pkg, 'maps', f'{args["world"]}.yaml')}])
    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('turtlebot4_navigation'), 'launch', 'nav2.launch.py')),
        launch_arguments=[('namespace', '/' + name), ('use_sim_time', 'true'),
                          ('params_file', os.path.join(pkg, 'config', f'nav2_{role}.yaml'))])

    return [
        SetLaunchConfiguration('namespace', '/' + name),
        SetLaunchConfiguration('use_sim_time', 'true'),
        # nav2_lifecycle_manager does nothing: activate_lifecycle_node does its work. The
        # launch of the TurtleBot 4 does not forward 'autostart', but it inherits it from here
        SetLaunchConfiguration('autostart', 'false'),
        GroupAction([PushRosNamespace(name), role_costmap, *localization_nodes(args)]),
        TimerAction(period=NAV2_DELAY_S, actions=[
            nav2,
            GroupAction([PushRosNamespace(name), activator(NAV2_NODES, NAV2_ACTIVATION_S)]),
        ]),
    ]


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
    return LaunchDescription([
        DeclareLaunchArgument('name', description='name of the robot (seeker_0, hider_0...)'),
        DeclareLaunchArgument('x', default_value='0.0', description='initial x (m)'),
        DeclareLaunchArgument('y', default_value='0.0', description='initial y (m)'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='initial yaw (rad)'),
        DeclareLaunchArgument('world', default_value='arena_9x9_vacio'),
        DeclareLaunchArgument('localization', default_value='ground_truth',
                              choices=['amcl', 'ground_truth']),
        OpaqueFunction(function=launch_setup),
    ])
