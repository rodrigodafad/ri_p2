from glob import glob

from setuptools import find_packages, setup

package = 'escondite_ri'

setup(
    name=package,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package]),
        ('share/' + package, ['package.xml']),
        ('share/' + package + '/launch', glob('launch/*.launch.py')),
        ('share/' + package + '/config', glob('config/*.yaml')),
        ('share/' + package + '/worlds', glob('worlds/*.sdf')),
        ('share/' + package + '/maps', glob('maps/*.yaml') + glob('maps/*.pgm')),
        ('share/' + package + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='pml75',
    maintainer_email='pml75@alu.ua.es',
    description='Multi-robot police and thieves game with TurtleBot 4, Gazebo and Nav2',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'gt_localization_node = escondite_ri.gt_localization_node:main',
        'controllers_node = escondite_ri.controllers_node:main',
        'referee_node = escondite_ri.referee_node:main',
        'perception_node = escondite_ri.perception_node:main',
        'brain_node = escondite_ri.brain_node:main',
        'role_costmap_node = escondite_ri.role_costmap_node:main',
        'activate_lifecycle_node = escondite_ri.activate_lifecycle_node:main',
        'simple_nav_node = escondite_ri.simple_nav_node:main',
        'endless_match_node = escondite_ri.endless_match_node:main',
    ]},
)
