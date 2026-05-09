"""
wall_follower.launch.py
=======================
Launches only the wall_follower_node — for use with a real TurtleBot3
(hardware bring-up done separately) or with the sensor_bridge_node in
CSV replay mode.

Usage:
    ros2 launch wall_follower_ros2 wall_follower.launch.py \\
        model_path:=/path/to/best_model_pipeline.pkl \\
        label_encoder_path:=/path/to/label_encoder.pkl
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    model_path_arg = DeclareLaunchArgument(
        'model_path',
        default_value='',
        description='Absolute path to the Phase 1 sklearn pipeline .pkl file',
    )
    le_path_arg = DeclareLaunchArgument(
        'label_encoder_path',
        default_value='',
        description='Absolute path to label_encoder.pkl',
    )
    scan_topic_arg = DeclareLaunchArgument(
        'scan_topic',
        default_value='/scan',
        description='LaserScan topic published by TurtleBot3',
    )
    cmd_vel_topic_arg = DeclareLaunchArgument(
        'cmd_vel_topic',
        default_value='/cmd_vel',
        description='Twist topic consumed by the robot base controller',
    )

    wall_follower_node = Node(
        package='wall_follower_ros2',
        executable='wall_follower_node',
        name='wall_follower_node',
        output='screen',
        parameters=[{
            'model_path':           LaunchConfiguration('model_path'),
            'label_encoder_path':   LaunchConfiguration('label_encoder_path'),
            'scan_topic':           LaunchConfiguration('scan_topic'),
            'cmd_vel_topic':        LaunchConfiguration('cmd_vel_topic'),
            'front_angle_deg':      30.0,
            'left_angle_deg':       30.0,
            'max_range_clamp':      5.0,
        }],
    )

    return LaunchDescription([
        model_path_arg,
        le_path_arg,
        scan_topic_arg,
        cmd_vel_topic_arg,
        wall_follower_node,
    ])
