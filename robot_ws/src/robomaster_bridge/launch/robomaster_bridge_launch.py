from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='robomaster_bridge',
            executable='cmd_vel_bridge',
            name='robomaster_cmd_vel_bridge',
            output='screen',
            parameters=[{
                'conn_type': 'rndis',
                'max_linear_speed': 1.0,
                'max_angular_speed_deg': 180.0,
                'drive_timeout': 5.0,
                'auto_stop_on_timeout': True,
                'cmd_vel_topic': '/cmd_vel_nav'
            }]
        )
    ])

