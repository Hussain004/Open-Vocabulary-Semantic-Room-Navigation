from setuptools import find_packages, setup

package_name = 'robomaster_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/' + package_name, ['package.xml']),
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name + '/launch', ['launch/robomaster_bridge_launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Hussain Habib',
    maintainer_email='27100016@lums.edu.pk',
    description='Bridge between ROS 2 cmd_vel and RoboMaster EP Core drive commands',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'cmd_vel_bridge = robomaster_bridge.cmd_vel_bridge:main',
        ],
    },
)
