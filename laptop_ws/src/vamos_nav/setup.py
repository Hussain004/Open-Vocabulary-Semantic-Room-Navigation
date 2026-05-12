from setuptools import setup
import os
from glob import glob

package_name = 'vamos_nav'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='VAMOS laptop-side: YOLO-World detector + semantic navigator',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            # Raspberry Pi camera bridge
            'camera_bridge       = vamos_nav.camera_bridge:main',
            # Main YOLO-World inference node
            'detector_node        = vamos_nav.detector_node:main',
            # VAMOS semantic state machine
            'search_navigate_node = vamos_nav.search_navigate_node:main',
            # Standalone debug viewer (no navigation)
            'lab_detector         = vamos_nav.lab_detector:main',
        ],
    },
)
