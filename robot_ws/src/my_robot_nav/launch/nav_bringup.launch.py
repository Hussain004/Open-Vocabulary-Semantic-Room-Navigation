from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.substitutions import LaunchConfiguration
import os

def generate_launch_description():
    pkg_share = get_package_share_directory('my_robot_nav')
    nav2_share = get_package_share_directory('nav2_bringup')

    # Use custom params file, or let it be overridden
    params_file = LaunchConfiguration('params_file', 
        default=os.path.join(pkg_share, 'config', 'nav2_params.yaml'))
    map_file = LaunchConfiguration('map',
        default=os.path.join(pkg_share, 'maps', 'map_rcs_lab.yaml'))
    use_sim_time = LaunchConfiguration('use_sim_time', default='False')

    return LaunchDescription([
        
        DeclareLaunchArgument(
            'map',
            default_value=os.path.join(pkg_share, 'maps', 'map_rcs_lab.yaml'),
            description='Full path to map yaml to load'
        ),

        DeclareLaunchArgument(
            'use_sim_time',
            default_value='False',
            description='Use simulation time'
        ),

        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(pkg_share, 'config', 'nav2_params.yaml'),
            description='Nav2 parameters file'
        ),

        # Robot State Publisher (publishes base_link -> lidar_link from URDF)
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': open(
                    os.path.join(pkg_share, 'urdf', 'my_robot.urdf')
                ).read(),
                'use_sim_time': use_sim_time
            }]
        ),

        # RF2O Laser Odometry (publishes odom -> base_link)
        Node(
            package='rf2o_laser_odometry',
            executable='rf2o_laser_odometry_node',
            name='rf2o_laser_odometry',
            output='screen',
            parameters=[{
                'laser_scan_topic': '/scan',
                'odom_topic': '/odom',
                'publish_tf': True,
                'base_frame_id': 'base_link',
                'odom_frame_id': 'odom',
                'init_pose_from_topic': '',
                'freq': 10.0,
                'use_sim_time': use_sim_time
            }]
        ),

        # AMCL + Map Server (publishes map -> odom)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_share, 'launch', 'localization_launch.py')
            ),
            launch_arguments={
                'map': map_file,
                'use_sim_time': use_sim_time,
                'params_file': params_file
            }.items()
        ),

        # Navigation 2 Stack
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_share, 'launch', 'navigation_launch.py')
            ),
            launch_arguments={
                'use_sim_time': use_sim_time,
                'params_file': params_file
            }.items()
        )
    ])

