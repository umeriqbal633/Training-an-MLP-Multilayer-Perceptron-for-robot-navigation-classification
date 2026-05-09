from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'wall_follower_ros2'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'worlds'),
            glob('worlds/*.world')),
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Umer Iqbal',
    maintainer_email='i242528@isb.nu.edu.pk',
    description='ANN-guided wall-following robot — ROS2 Humble',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'wall_follower_node   = wall_follower_ros2.wall_follower_node:main',
            'sensor_bridge_node   = wall_follower_ros2.sensor_bridge_node:main',
        ],
    },
)
