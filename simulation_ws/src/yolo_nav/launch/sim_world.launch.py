import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable
from launch_ros.actions import Node


def generate_launch_description():
    pkg_yolo_nav  = get_package_share_directory('yolo_nav')
    pkg_tb3_gz    = get_package_share_directory('turtlebot3_gazebo')
    pkg_tb3_desc  = get_package_share_directory('turtlebot3_description')

    world_file     = os.path.join(pkg_yolo_nav, 'worlds', 'semantic_world.sdf')
    waffle_pi_sdf  = os.path.join(pkg_tb3_gz, 'models', 'turtlebot3_waffle_pi', 'model.sdf')
    urdf_file      = os.path.join(pkg_tb3_desc, 'urdf', 'turtlebot3_waffle_pi.urdf')

    with open(urdf_file, 'r') as f:
        robot_desc = f.read()

    # tell Gazebo where to find model:// URIs for both TB3 packages
    gz_resource_path = ':'.join([
        '/opt/ros/jazzy/share',
        os.path.join(pkg_tb3_gz, 'models'),
        os.path.join(pkg_tb3_desc, '..'),  # one level up from turtlebot3_description
    ])

    return LaunchDescription([

        SetEnvironmentVariable('TURTLEBOT3_MODEL', 'waffle_pi'),
        SetEnvironmentVariable(
            'GZ_SIM_RESOURCE_PATH',
            ':'.join([
                '/opt/ros/jazzy/share',
                '/opt/ros/jazzy/share/turtlebot3_gazebo/models',  # fixes robot mesh + turtlebot3_common
                os.path.expanduser('~/.gz/fuel/fuel.gazebosim.org/openrobotics/models'),  # fixes stop sign + dumpster textures
            ])
        ),

        # 1. Launch Gazebo with our custom world
        ExecuteProcess(
            cmd=['gz', 'sim', '-r', world_file],
            output='screen'
        ),

        # 2. Robot State Publisher (for TF tree, used by Nav2 and RViz)
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': robot_desc,
                'use_sim_time': True
            }]
        ),

        # 3. Spawn Waffle Pi from its native SDF (has correct Harmonic plugins)
        Node(
            package='ros_gz_sim',
            executable='create',
            arguments=[
                '-name', 'turtlebot3_waffle_pi',
                '-file', waffle_pi_sdf,
                '-x', '0.0',
                '-y', '0.0',
                '-z', '0.01',
                '-Y', '0.00'
            ],
            output='screen'
        ),

        # 4. Bridge Gazebo <-> ROS2 topics
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            parameters=[{
                'config_file': os.path.join(
                    get_package_share_directory('yolo_nav'),
                    'config', 'bridge_config.yaml'
                )
            }],
            output='screen'
        ),

        Node(
            package='yolo_nav',
            executable='twist_relay',
            name='twist_relay',
            output='screen'
        ),

        # Bridge the broken namespace TF tree to the real odom tree
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='namespace_tf_bridge',
            arguments=[
                '0', '0', '0', '0', '0', '0',
                'base_footprint',
                '${namespace}base_footprint'
            ],
            output='screen'
        ),

        

        # Bridge base_scan (what the sensor actually publishes) 
        # to the TF tree (which calls it ${namespace}base_scan)
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='base_scan_bridge',
            arguments=[
                '0', '0', '0', '0', '0', '0',
                'base_footprint',
                'base_scan'
            ],
            output='screen'
        ),

    ])