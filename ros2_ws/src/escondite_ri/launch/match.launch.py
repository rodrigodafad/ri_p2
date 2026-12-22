"""Full match: Gazebo with the TurtleBot 4 -> localization and Nav2 -> referee and brains.

  ros2 launch escondite_ri match.launch.py
  ros2 launch escondite_ri match.launch.py world:=arena_9x9_cajas localization:=amcl

With sim_robots.launch.py and nav2_robots.launch.py already running in other terminals:

  ros2 launch escondite_ri match.launch.py only_game:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, Shutdown, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace

from escondite_ri import match_config

NAV2_DELAY_S = 20.0      # Gazebo and the robots need this time to start
GAME_DELAY_S = 65.0      # and Nav2 about 45 s more
TF = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
ARGUMENTS = ('config', 'world', 'localization', 'gui', 'light', 'rviz', 'game_rviz', 'only_game',
             'with_perception', 'with_brains', 'show_policy', 'exit_when_done', 'results_dir')


def game_nodes(args: dict[str, str], cfg: dict) -> list:
    '''
    Referee of the match, and perception and brain of each robot.

    Parameters:
    ------------------
    args: arguments of the launch.
    cfg: configuration of the match.

    Return:
    -----------
    List of launch actions.
    '''
    exit_when_done = args['exit_when_done'] == 'true'
    common = {'use_sim_time': True, 'config': args['config']}
    nodes = [Node(
        package='escondite_ri', executable='referee_node', output='screen',
        parameters=[common, {'world': args['world'], 'localization': args['localization'],
                             'results_dir': args['results_dir'],
                             'exit_when_done': exit_when_done}],
        # Without this, Gazebo and Nav2 would go on when the referee ends
        on_exit=Shutdown(reason='end of the match') if exit_when_done else None)]

    brain = {'world': args['world']}
    if args['show_policy']:       # if it is empty, the node decides
        brain['show_policy'] = args['show_policy'] == 'true'
    for name in cfg['robots']:
        group = [PushRosNamespace(name)]
        if args['with_perception'] == 'true':
            group.append(Node(package='escondite_ri', executable='perception_node',
                              output='screen', remappings=TF, parameters=[common]))
        if args['with_brains'] == 'true':
            group.append(Node(package='escondite_ri', executable='brain_node',
                              output='screen', remappings=TF, parameters=[common, brain]))
        nodes.append(GroupAction(group))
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
    pkg = get_package_share_directory('escondite_ri')
    args = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    cfg = match_config.load_config(args['config'])
    args['world'] = args['world'] or cfg['scenario']['world']
    args['localization'] = args['localization'] or cfg['localization']['mode']

    game = game_nodes(args, cfg)
    if args['game_rviz'] == 'true':
        game.append(Node(
            package='rviz2', executable='rviz2', output='screen',
            arguments=['-d', os.path.join(pkg, 'rviz', 'escondite.rviz')],
            remappings=[('/tf', '/seeker_0/tf'), ('/tf_static', '/seeker_0/tf_static')],
            parameters=[{'use_sim_time': True}]))
    if args['only_game'] == 'true':
        return game

    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'sim_robots.launch.py')),
        launch_arguments=[(name, args[name]) for name in ('config', 'world', 'gui', 'light')])
    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'nav2_robots.launch.py')),
        launch_arguments=[(name, args[name])
                          for name in ('config', 'world', 'localization', 'rviz')])
    return [simulation,
            TimerAction(period=NAV2_DELAY_S, actions=[navigation]),
            TimerAction(period=GAME_DELAY_S, actions=game)]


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
        DeclareLaunchArgument('gui', default_value='true',
                              description='false = Gazebo without window'),
        DeclareLaunchArgument('light', default_value='false',
                              description='true = robots without cliff/IR sensors nor camera'),
        DeclareLaunchArgument('rviz', default_value='',
                              description='robot to show in the RViz2 of the TurtleBot 4'),
        DeclareLaunchArgument('game_rviz', default_value='false',
                              description='true = RViz2 with rviz/escondite.rviz'),
        DeclareLaunchArgument('only_game', default_value='false',
                              description='true = only referee, perception and brains'),
        DeclareLaunchArgument('with_perception', default_value='true'),
        DeclareLaunchArgument('with_brains', default_value='true'),
        DeclareLaunchArgument('show_policy', default_value='',
                              description='true | false (empty = false only with RL)'),
        DeclareLaunchArgument('exit_when_done', default_value='false'),
        DeclareLaunchArgument('results_dir', default_value='',
                              description='folder of the metrics (empty = do not save them)'),
        OpaqueFunction(function=launch_setup),
    ])
