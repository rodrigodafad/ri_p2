"""A TurtleBot 4 lite in its namespace, inside the Gazebo started by sim_robots.launch.py.

There is a process per robot: the launch files of the TurtleBot 4 and the Create 3 read the
global configuration 'namespace', so two robots in the same process would overwrite it.

  ros2 launch escondite_ri robot_tb4.launch.py name:=seeker_0 x:=-0.8 color:=blue
"""
import os
import re

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, SetLaunchConfiguration)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace

from escondite_ri import match_config

# Color band of the role, the one the camera of the rival detects
BAND = """
  <link name="color_band">
    <visual>
      <geometry><cylinder radius="0.178" length="0.05"/></geometry>
      <material name="color_band"><color rgba="{r} {g} {b} {a}"/></material>
    </visual>
  </link>
  <joint name="color_band_joint" type="fixed">
    <parent link="base_link"/>
    <child link="color_band"/>
    <origin xyz="0 0 0.055" rpy="0 0 0"/>
  </joint>
  <gazebo reference="color_band">
    <visual>
      <material>
        <ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>
        <emissive>{er} {eg} {eb} 1</emissive>
      </material>
    </visual>
  </gazebo>
</robot>"""
GLOW = 0.4               # emissive part of the color of the band

SENSORS_PLUGIN = re.compile(r'<plugin[^>]*gz::sim::systems::Sensors.*?</plugin>', re.S)
# Removed in the light mode: the cliff and IR sensors of the Create 3 (12 LiDARs at 62 Hz) and
# the camera. Nav2 only needs the LiDAR
HEAVY_SENSORS = re.compile(
    r'<sensor name="(cliff_|ir_intensity_|rgbd_camera)[^"]*".*?</sensor>', re.S)
LIDAR_RATE = re.compile(r'(<sensor name="rplidar".*?<update_rate>)[^<]*', re.S)
LIGHT_LIDAR_HZ = 10      # instead of 62

TF = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
SIM = {'use_sim_time': True}
ARGUMENTS = ('name', 'x', 'y', 'yaw', 'color', 'world', 'light')


def robot_urdf(name: str, rgba: tuple[float, ...], light: bool) -> str:
    '''
    Model of the TurtleBot 4 lite with the color band of its role.

    Parameters:
    ------------------
    name: name of the robot.
    rgba: color of the band.
    light: True to remove the sensors that Nav2 does not use.

    Return:
    -----------
    Content of the URDF.
    '''
    path = os.path.join(get_package_share_directory('turtlebot4_description'), 'urdf', 'lite',
                        'turtlebot4.urdf.xacro')
    urdf = xacro.process_file(
        path, mappings={'gazebo': 'ignition', 'namespace': '/' + name}).toxml()
    # The world loads the sensor system once. If each robot brings its own, Gazebo creates two
    # scenes and sometimes crashes
    urdf, found = SENSORS_PLUGIN.subn('', urdf)
    if found != 1:
        raise RuntimeError('The URDF of the TurtleBot 4 has changed: check its sensor system')
    if light:
        urdf = LIDAR_RATE.sub(rf'\g<1>{LIGHT_LIDAR_HZ}', HEAVY_SENSORS.sub('', urdf))
    r, g, b, a = rgba
    band = BAND.format(r=r, g=g, b=b, a=a, er=r * GLOW, eg=g * GLOW, eb=b * GLOW)
    return urdf[:urdf.rindex('</robot>')] + band


def static_tf(name: str, parent: str, child: str, yaw: str = '0', pitch: str = '0') -> Node:
    '''
    Fixed transform between two frames in the same position.

    Parameters:
    ------------------
    name: name of the node.
    parent: parent frame.
    child: child frame.
    yaw: rotation in radians.
    pitch: rotation in radians.

    Return:
    -----------
    Launch action.
    '''
    return Node(package='tf2_ros', executable='static_transform_publisher', name=name,
                output='screen', remappings=TF,
                arguments=['0', '0', '0', yaw, pitch, '0', parent, child])


def create3_node(executable: str, params_file: str = '', params: dict | None = None) -> Node:
    '''
    Node of the Create 3 base.

    Parameters:
    ------------------
    executable: name of the node in irobot_create_nodes.
    params_file: its configuration file in irobot_create_common_bringup, if it has one.
    params: parameters that are not in the file.

    Return:
    -----------
    Launch action.
    '''
    config = os.path.join(get_package_share_directory('irobot_create_common_bringup'), 'config')
    files = [os.path.join(config, params_file)] if params_file else []
    return Node(package='irobot_create_nodes', executable=executable, name=executable,
                output='screen', remappings=TF, parameters=[*files, SIM, params or {}])


def create3_nodes(name: str) -> list:
    '''
    The same nodes as create3_nodes.launch.py of irobot_create_common_bringup, but with
    controllers_node instead of the controller spawners.

    Parameters:
    ------------------
    name: name of the robot.

    Return:
    -----------
    List of launch actions.
    '''
    return [
        Node(package='escondite_ri', executable='controllers_node', output='screen'),
        static_tf('tf_namespaced_odom_publisher', 'odom', f'/{name}/odom'),
        static_tf('tf_namespaced_base_link_publisher', f'/{name}/base_link', 'base_link'),
        create3_node('hazards_vector_publisher', 'hazard_vector_params.yaml'),
        create3_node('ir_intensity_vector_publisher', 'ir_intensity_vector_params.yaml'),
        create3_node('motion_control', params={'safety_override': 'backup_only'}),
        create3_node('wheel_status_publisher', 'wheel_status_params.yaml'),
        create3_node('mock_publisher', 'mock_params.yaml'),
        create3_node('robot_state', 'robot_state_params.yaml'),
        create3_node('kidnap_estimator_publisher', 'kidnap_estimator_params.yaml'),
        create3_node('ui_mgr', 'ui_mgr_params.yaml', {'gazebo': 'ignition'}),
    ]


def include(package: str, file: str, args: dict[str, str]) -> IncludeLaunchDescription:
    '''
    Launch file of another package.

    Parameters:
    ------------------
    package: name of the package.
    file: name of the launch file.
    args: arguments for it.

    Return:
    -----------
    Launch action.
    '''
    path = os.path.join(get_package_share_directory(package), 'launch', file)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=list(args.items()))


def robot_group(args: dict[str, str]) -> GroupAction:
    '''
    Everything a robot needs: model, bridges with Gazebo, Create 3 nodes and transforms.

    Parameters:
    ------------------
    args: arguments of the launch.

    Return:
    -----------
    Launch action.
    '''
    name, world = args['name'], args['world']
    gz_robot = f'{name}/turtlebot4'         # the same name as in turtlebot4_spawn
    gz_dock = f'{name}/standard_dock'       # it is not created, but the bridges ask for it
    urdf = robot_urdf(name, match_config.COLORS[args['color']], args['light'] == 'true')
    return GroupAction([
        PushRosNamespace(name),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             output='screen', remappings=TF, parameters=[SIM, {'robot_description': urdf}]),
        Node(package='joint_state_publisher', executable='joint_state_publisher',
             output='screen', remappings=TF, parameters=[SIM]),
        Node(package='ros_gz_sim', executable='create', output='screen',
             arguments=['-world', world, '-name', gz_robot, '-x', args['x'], '-y', args['y'],
                        '-z', '0.0', '-Y', args['yaw'], '-topic', 'robot_description']),
        include('turtlebot4_gz_bringup', 'ros_gz_bridge.launch.py',
                {'model': 'lite', 'robot_name': gz_robot, 'dock_name': gz_dock,
                 'namespace': '/' + name, 'world': world}),
        include('irobot_create_gz_bringup', 'create3_gz_nodes.launch.py',
                {'robot_name': gz_robot, 'dock_name': gz_dock}),
        *create3_nodes(name),
        # From the frames of the URDF to the ones of the Gazebo sensors, as in turtlebot4_spawn
        static_tf('rplidar_stf', 'rplidar_link', f'{gz_robot}/rplidar_link/rplidar'),
        static_tf('camera_stf', 'oakd_rgb_camera_optical_frame',
                  f'{gz_robot}/oakd_rgb_camera_frame/rgbd_camera', '1.5707', '-1.5707'),
    ])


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
    return [
        # The launch files of the TurtleBot 4 and the Create 3 read these global values
        SetLaunchConfiguration('namespace', '/' + args['name']),
        SetLaunchConfiguration('world', args['world']),
        SetLaunchConfiguration('model', 'lite'),
        SetLaunchConfiguration('use_sim_time', 'true'),
        robot_group(args),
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
        DeclareLaunchArgument('color', default_value='blue',
                              choices=list(match_config.COLORS)),
        DeclareLaunchArgument('world', default_value='arena_9x9_vacio'),
        DeclareLaunchArgument('light', default_value='false',
                              description='true = without cliff/IR sensors nor camera'),
        OpaqueFunction(function=launch_setup),
    ])
