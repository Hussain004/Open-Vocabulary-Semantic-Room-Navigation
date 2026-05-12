import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    pkg_yolo_nav  = get_package_share_directory('yolo_nav')
    pkg_nav2      = get_package_share_directory('nav2_bringup')

    map_file    = os.path.join(
        pkg_yolo_nav, 'maps', 'semantic_apartment_map.yaml')
    params_file = os.path.join(
        pkg_yolo_nav, 'config', 'nav2_params.yaml')

    localization = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_nav2, 'launch', 'localization_launch.py')
        ),
        launch_arguments={
            'map':          map_file,
            'use_sim_time': 'True',
            'params_file':  params_file,
        }.items()
    )

    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_nav2, 'launch', 'navigation_launch.py')
        ),
        launch_arguments={
            'use_sim_time': 'True',
            'params_file':  params_file,
        }.items()
    )

    return LaunchDescription([localization, navigation])