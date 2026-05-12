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
    description='VAMOS distributed semantic navigation for Robomaster EP Core',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # Runs on Raspberry Pi 5 only
            'camera_bridge = vamos_nav.camera_bridge:main',
        ],
    },
)
