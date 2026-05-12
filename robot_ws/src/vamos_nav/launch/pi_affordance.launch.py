"""
pi_affordance.launch.py  —  Run on the Raspberry Pi 5

Starts everything the robot needs:
  1. Robomaster cmd_vel bridge    (robomaster_bridge pkg)
  2. RPLiDAR driver               (rplidar_ros pkg)
  3. RF2O laser odometry          (rf2o_laser_odometry pkg)
  4. Robot State Publisher        (TF: base_link → lidar_link)
  5. Nav2 full stack              (AMCL + planner + controller)
  6. Camera bridge                (vamos_nav pkg) — streams JPEG to laptop

Run:
    ros2 launch vamos_nav pi_affordance.launch.py

Override map:
    ros2 launch vamos_nav pi_affordance.launch.py \
        map:=/home/pi/maps/my_lab_map.yaml
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    my_robot_nav_share = get_package_share_directory('my_robot_nav')
    nav2_share         = get_package_share_directory('nav2_bringup')
    rplidar_ros_share  = get_package_share_directory('rplidar_ros')

    map_file    = LaunchConfiguration('map',
        default=os.path.join(my_robot_nav_share, 'maps', 'map_rcs_lab.yaml'))
    params_file = LaunchConfiguration('params_file',
        default=os.path.join(my_robot_nav_share, 'config', 'nav2_params.yaml'))

    return LaunchDescription([

        DeclareLaunchArgument(
            'map',
            default_value=os.path.join(
                my_robot_nav_share, 'maps', 'map_rcs_lab.yaml'),
            description='Full path to the map YAML file'),

        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(
                my_robot_nav_share, 'config', 'nav2_params.yaml'),
            description='Nav2 params file'),

        # ── 1. Robomaster EP Core chassis bridge ──────────────────────────────
        Node(
            package='robomaster_bridge',
            executable='cmd_vel_bridge',
            name='robomaster_cmd_vel_bridge',
            output='screen',
            parameters=[{
                'conn_type':           'rndis',
                'max_linear_speed':     0.5,
                'max_angular_speed_deg': 180.0,
                'cmd_vel_topic':        '/cmd_vel_smoothed',
            }]
        ),

        # ── 2. RPLiDAR ────────────────────────────────────────────────────────
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(rplidar_ros_share, 'launch', 'rplidar_a2m12_launch.py'))
        ),

        # ── 3. Robot State Publisher ──────────────────────────────────────────
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': open(
                    os.path.join(my_robot_nav_share, 'urdf', 'my_robot.urdf')
                ).read(),
                'use_sim_time': False,
            }]
        ),

        # ── 4. RF2O Laser Odometry ────────────────────────────────────────────
        Node(
            package='rf2o_laser_odometry',
            executable='rf2o_laser_odometry_node',
            name='rf2o_laser_odometry',
            output='screen',
            parameters=[{
                'laser_scan_topic': '/scan',
                'odom_topic':       '/odom',
                'publish_tf':        True,
                'base_frame_id':    'base_link',
                'odom_frame_id':    'odom',
                'freq':              10.0,
                'use_sim_time':      False,
            }]
        ),

        # ── 5. Nav2: AMCL + Map Server ────────────────────────────────────────
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_share, 'launch', 'localization_launch.py')),
            launch_arguments={
                'map':          map_file,
                'use_sim_time': 'False',
                'params_file':  params_file,
            }.items()
        ),

        # ── 6. Nav2: Planner + Controller + Smoother ──────────────────────────
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_share, 'launch', 'navigation_launch.py')),
            launch_arguments={
                'use_sim_time': 'False',
                'params_file':  params_file,
            }.items()
        ),

        # ── 7. Camera bridge (Pi 5 → /camera/image_raw/compressed) ───────────
        Node(
            package='vamos_nav',
            executable='camera_bridge',
            name='camera_bridge',
            output='screen',
            parameters=[{
                'conn_type':    'rndis',
                'jpeg_quality':  75,
                'publish_fps':   15.0,
            }]
        ),
    ])
