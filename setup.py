from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'magpie_perception'

setup(
    name=package_name,
    version='2.0.0',
    packages=find_packages(where='src', exclude=['test']),
    package_dir={'': 'src'},
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='William Xie',
    maintainer_email='wixi6454@colorado.edu',
    description='Vision perception services for MAGPIE',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'perception_server = magpie_perception.perception_server:main',
        ],
    },
)
