import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_rviz_config = os.path.expanduser('~/nav2_config.rviz')

    return LaunchDescription([

        DeclareLaunchArgument(
            'use_rviz',
            default_value='true',
            description='Whether to start RViz2 from this launch file.'),

        DeclareLaunchArgument(
            'rviz_config',
            default_value=default_rviz_config,
            description='Absolute path to RViz config file.'),

        # YOLO-World detector 
        Node(
            package='vamos_nav',
            executable='detector_node',
            name='detector_node',
            output='screen',
            parameters=[{
                'target_object':        'teddy bear',
                'confidence_threshold':  0.20,
                'model_path':           'yolov8s-worldv2.pt',
                'hfov_deg':              80.0,
                'image_width':           848,
                'inference_width':       640,
                'inference_height':      360,
                'max_inference_fps':     10.0,
                'jpeg_quality':          75,
                'qos_reliability':      'best_effort',
                'stats_period_sec':      5.0,
            }]
        ),

        # RViz2
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', LaunchConfiguration('rviz_config')],
            condition=IfCondition(LaunchConfiguration('use_rviz')),
        ),

        # rqt_image_view (YOLO debug feed)
        Node(
            package='rqt_image_view',
            executable='rqt_image_view',
            name='rqt_image_view',
            output='screen',
            arguments=['/yolo_debug_image/compressed'],
        ),
    ])