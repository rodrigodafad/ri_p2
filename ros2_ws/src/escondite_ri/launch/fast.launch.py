"""Fast mode, to test the brains (mostly the RL models): rounds without end.

Instead of the TurtleBot 4 and Nav2 (about 100 processes with two robots), each robot is a
cylinder moved by Gazebo's VelocityControl and simple_nav_node replaces Nav2. The referee is
endless_match_node, which puts the robots in random cells after each round. brain_node is the
same one as in the full match.

  ros2 launch escondite_ri fast.launch.py world:=arena_9x9_cajas
  ros2 launch escondite_ri fast.launch.py world:=arena_9x9_vacio gui:=false
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable, Shutdown, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace

from escondite_ri import match_config

GAME_DELAY_S = 5.0               # Gazebo and the robots need this time to start
PREEMPTION_DISTANCE_M = 0.35     # the next cell is asked for before arriving, without stops
SIM = {'use_sim_time': True}
TF = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
ARGUMENTS = ('config', 'world', 'gui', 'rviz', 'speed', 'rate', 'round_time', 'epsilon',
             'results_dir', 'max_rounds', 'show_policy')

ROBOT = """<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <link name="base_link">
      <pose>0 0 0.1 0 0 0</pose>
      <inertial>
        <mass>5.0</mass>
        <inertia><ixx>0.05</ixx><iyy>0.05</iyy><izz>0.07</izz></inertia>
      </inertial>
      <collision name="body">
        <geometry><cylinder><radius>0.17</radius><length>0.2</length></cylinder></geometry>
        <!-- No friction: VelocityControl sets the speed -->
        <surface><friction><ode><mu>0</mu><mu2>0</mu2></ode></friction></surface>
      </collision>
      <visual name="body">
        <geometry><cylinder><radius>0.17</radius><length>0.2</length></cylinder></geometry>
        <material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material>
      </visual>
      <visual name="nose">
        <pose>0.12 0 0.105 0 0 0</pose>
        <geometry><box><size>0.1 0.06 0.02</size></box></geometry>
        <material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse></material>
      </visual>
    </link>
    <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
      <topic>/model/{name}/cmd_vel</topic>
    </plugin>
    <plugin filename="gz-sim-odometry-publisher-system"
            name="gz::sim::systems::OdometryPublisher">
      <odom_topic>/model/{name}/odometry</odom_topic>
      <odom_frame>map</odom_frame>
      <robot_base_frame>base_link</robot_base_frame>
      <odom_publish_frequency>30</odom_publish_frequency>
      <dimensions>2</dimensions>
    </plugin>
  </model>
</sdf>"""


def bridge(ros_topic: str, gz_topic: str, ros_type: str, gz_type: str,
           direction: str = 'GZ_TO_ROS') -> dict[str, str]:
    '''
    Entry of the ros_gz_bridge configuration.

    Parameters:
    ------------------
    ros_topic: name of the topic in ROS 2.
    gz_topic: name of the topic in Gazebo.
    ros_type: type of the ROS 2 message.
    gz_type: type of the Gazebo message.
    direction: 'GZ_TO_ROS' or 'ROS_TO_GZ'.

    Return:
    -----------
    Dictionary with the entry.
    '''
    return {'ros_topic_name': ros_topic, 'gz_topic_name': gz_topic, 'ros_type_name': ros_type,
            'gz_type_name': gz_type, 'direction': direction}


def write_bridges(names: list[str]) -> str:
    '''
    Write the bridges of the clock and of the speed and pose of every robot, so that a single
    parameter_bridge does it all.

    Parameters:
    ------------------
    names: names of the robots.

    Return:
    -----------
    Path to the file.
    '''
    bridges = [bridge('/clock', '/clock', 'rosgraph_msgs/msg/Clock', 'gz.msgs.Clock')]
    for name in names:
        bridges.append(bridge(f'/{name}/cmd_vel', f'/model/{name}/cmd_vel',
                              'geometry_msgs/msg/Twist', 'gz.msgs.Twist', 'ROS_TO_GZ'))
        bridges.append(bridge(f'/{name}/sim_ground_truth_pose', f'/model/{name}/odometry',
                              'nav_msgs/msg/Odometry', 'gz.msgs.Odometry'))
    path = os.path.join(tempfile.gettempdir(), 'escondite_fast_bridges.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(bridges, f)
    return path


def gazebo_actions(args: dict[str, str], robots: list[tuple]) -> list:
    '''
    Gazebo with the world, the robots and the bridges.

    Parameters:
    ------------------
    args: arguments of the launch.
    robots: robots of the match, as given by match_config.list_robots.

    Return:
    -----------
    List of launch actions.
    '''
    pkg = get_package_share_directory('escondite_ri')
    gz_args = os.path.join(pkg, 'worlds', f'{args["world"]}.sdf') + ' -r -v 1'
    if args['gui'] != 'true':
        gz_args += ' -s --headless-rendering'
    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
            launch_arguments=[('gz_args', gz_args)]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='bridges',
             output='screen',
             parameters=[{'config_file': write_bridges([name for name, *_ in robots])}]),
    ]
    for name, _, x, y, yaw, (r, g, b, _) in robots:
        actions.append(Node(
            package='ros_gz_sim', executable='create', output='screen',
            arguments=['-world', args['world'], '-name', name,
                       '-string', ROBOT.format(name=name, r=r, g=g, b=b),
                       '-x', str(x), '-y', str(y), '-z', '0.0', '-Y', str(yaw)]))
    return actions


def game_nodes(args: dict[str, str], robots: list[tuple]) -> list:
    '''
    Referee of the rounds, and navigation and brain of each robot.

    Parameters:
    ------------------
    args: arguments of the launch.
    robots: robots of the match, as given by match_config.list_robots.

    Return:
    -----------
    List of launch actions.
    '''
    common = {'config': args['config'], 'world': args['world']}
    max_rounds = int(args['max_rounds'])
    nodes = [Node(package='escondite_ri', executable='endless_match_node', output='screen',
                  parameters=[SIM, common, {'round_time': float(args['round_time']),
                                            'max_rounds': max_rounds,
                                            'results_dir': args['results_dir']}],
                  on_exit=Shutdown(reason='end of the rounds') if max_rounds > 0 else None)]
    brain = {**common, 'rate_hz': float(args['rate']), 'epsilon': float(args['epsilon']),
             'preemption_distance_m': PREEMPTION_DISTANCE_M}
    if args['show_policy']:       # if it is empty, the node decides
        brain['show_policy'] = args['show_policy'] == 'true'
    for name, *_ in robots:
        nodes.append(GroupAction([
            PushRosNamespace(name),
            Node(package='escondite_ri', executable='simple_nav_node', output='screen',
                 remappings=TF, parameters=[SIM, {'speed': float(args['speed'])}]),
            Node(package='escondite_ri', executable='brain_node', output='screen',
                 remappings=TF, parameters=[SIM, brain]),
        ]))
    return nodes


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
    cfg = match_config.load_config(args['config'])
    args['world'] = args['world'] or cfg['scenario']['world']
    robots = match_config.list_robots(cfg)

    game = game_nodes(args, robots)
    if args['rviz'] == 'true':
        rviz = os.path.join(get_package_share_directory('escondite_ri'), 'rviz',
                            'escondite.rviz')
        game.append(Node(package='rviz2', executable='rviz2', output='screen',
                         parameters=[SIM], arguments=['-d', rviz],
                         remappings=[('/tf', '/seeker_0/tf'),
                                     ('/tf_static', '/seeker_0/tf_static')]))
    return [*gazebo_actions(args, robots), TimerAction(period=GAME_DELAY_S, actions=game)]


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
    config = os.path.join(get_package_share_directory('escondite_ri'), 'config',
                          'match_rl.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=config,
                              description='configuration of the match'),
        DeclareLaunchArgument('world', default_value='',
                              description='replaces scenario.world of the configuration'),
        DeclareLaunchArgument('gui', default_value='true',
                              description='false = Gazebo without window'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('speed', default_value='1.0', description='m/s'),
        DeclareLaunchArgument('epsilon', default_value='0.0',
                              description='random actions of the RL brains (0 = none)'),
        DeclareLaunchArgument('rate', default_value='5.0',
                              description='decisions per second of each brain'),
        DeclareLaunchArgument('round_time', default_value='60.0',
                              description='s; without captures, the thief wins'),
        DeclareLaunchArgument('results_dir', default_value='',
                              description='folder of the metrics (empty = do not save them)'),
        DeclareLaunchArgument('max_rounds', default_value='0',
                              description='rounds to play (0 = no limit)'),
        DeclareLaunchArgument('show_policy', default_value='',
                              description='true | false (empty = false only with RL)'),
        SetEnvironmentVariable('GZ_IP', '127.0.0.1'),
        OpaqueFunction(function=launch_setup),
    ])
