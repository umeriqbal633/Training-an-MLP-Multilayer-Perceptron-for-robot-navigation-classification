"""
simulation.launch.py
====================
Full simulation launch:
  1. Gazebo with maze_world.world
  2. TurtleBot3 Waffle Pi spawned at (0, 0, 0)
  3. robot_state_publisher (URDF → TF)
  4. wall_follower_node (ANN inference)

Prerequisites (install once in WSL2):
    sudo apt install ros-humble-turtlebot3-gazebo \\
                     ros-humble-turtlebot3-description \\
                     ros-humble-gazebo-ros-pkgs

Usage:
    export TURTLEBOT3_MODEL=waffle_pi
    ros2 launch wall_follower_ros2 simulation.launch.py \\
        model_path:=/path/to/best_model_pipeline.pkl \\
        label_encoder_path:=/path/to/label_encoder.pkl
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription,
    SetEnvironmentVariable, TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():

    # ── Args ──────────────────────────────────────────────────────────────────
    model_path_arg = DeclareLaunchArgument('model_path',         default_value='')
    le_path_arg    = DeclareLaunchArgument('label_encoder_path', default_value='')
    use_sim_time   = DeclareLaunchArgument('use_sim_time',       default_value='true')

    # ── Paths ─────────────────────────────────────────────────────────────────
    pkg_share   = get_package_share_directory('wall_follower_ros2')
    world_file  = os.path.join(pkg_share, 'worlds', 'maze_world.world')

    tb3_gazebo_share = FindPackageShare('turtlebot3_gazebo')

    # ── Set TurtleBot3 model ──────────────────────────────────────────────────
    set_tb3_model = SetEnvironmentVariable('TURTLEBOT3_MODEL', 'waffle_pi')

    # ── Gazebo server + client ────────────────────────────────────────────────
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('gazebo_ros'), 'launch', 'gazebo.launch.py'])
        ]),
        launch_arguments={
            'world':   world_file,
            'verbose': 'false',
            'pause':   'false',
        }.items(),
    )

    # ── Spawn TurtleBot3 ──────────────────────────────────────────────────────
    spawn_robot = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-entity', 'turtlebot3_waffle_pi',
            '-file',   PathJoinSubstitution([
                tb3_gazebo_share, 'models',
                'turtlebot3_waffle_pi', 'model.sdf'
            ]),
            '-x', '0.0', '-y', '0.0', '-z', '0.01',
            '-R', '0.0', '-P', '0.0', '-Y', '0.0',
        ],
        output='screen',
    )

    # ── Robot state publisher ─────────────────────────────────────────────────
    robot_state_publisher = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                tb3_gazebo_share, 'launch', 'robot_state_publisher.launch.py'
            ])
        ]),
        launch_arguments={'use_sim_time': LaunchConfiguration('use_sim_time')}.items(),
    )

    # ── ANN wall follower node (delayed 5 s to let Gazebo fully start) ────────
    wall_follower = TimerAction(
        period=5.0,
        actions=[Node(
            package='wall_follower_ros2',
            executable='wall_follower_node',
            name='wall_follower_node',
            output='screen',
            parameters=[{
                'model_path':         LaunchConfiguration('model_path'),
                'label_encoder_path': LaunchConfiguration('label_encoder_path'),
                'scan_topic':         '/scan',
                'cmd_vel_topic':      '/cmd_vel',
                'front_angle_deg':    30.0,
                'left_angle_deg':     30.0,
                'max_range_clamp':    5.0,
                'use_sim_time':       LaunchConfiguration('use_sim_time'),
            }],
        )],
    )

    return LaunchDescription([
        set_tb3_model,
        model_path_arg,
        le_path_arg,
        use_sim_time,
        gazebo_launch,
        robot_state_publisher,
        spawn_robot,
        wall_follower,
    ])
