import os

from glob import glob
from setuptools import setup

package_name = 'yolo_nav'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Install launch files
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        # Install world files
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
        # Install maps
        (os.path.join('share', package_name, 'maps'), glob('maps/*')),
        # Install config
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Hussain Habib',
    maintainer_email='27100016@lums.edu.pk',
    description='YOLO Navigation (Simulation)',
    license='Apache License 2.0',
    entry_points={
        'console_scripts': [
            'detector_node = yolo_nav.detector_node:main',
            'search_navigate_node = yolo_nav.search_navigate_node:main',
            'twist_relay = yolo_nav.twist_relay:main',
        ],
    },
)