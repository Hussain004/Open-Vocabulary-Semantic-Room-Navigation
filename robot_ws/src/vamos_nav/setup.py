import os

from glob import glob
from setuptools import setup

package_name = 'vamos_nav'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Hussain Habib',
    maintainer_email='27100016@lums.edu.pk',
    description='VAMOS distributed semantic navigation for Robomaster EP Core',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'camera_bridge = vamos_nav.camera_bridge:main',
        ],
    },
)
