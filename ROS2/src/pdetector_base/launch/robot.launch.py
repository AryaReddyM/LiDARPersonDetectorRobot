from launch import LaunchDescription
from launch_ros.actions import Node

LIDAR_PORT = '/dev/serial/by-id/TODO_FILL_IN_LIDAR_SERIAL_ID'
LIDAR_BAUDRATE = 460800
LASER_X = 'TODO_FILL_IN_METERS_FORWARD_OF_AXLE_CENTER'
LASER_Z = 'TODO_FILL_IN_METERS_ABOVE_GROUND'
LASER_YAW = '0.0'

def generate_launch_description():
    return LaunchDescription([
        Node(package='pdetector_base', executable='esp_comms', output='screen', respawn=True, respawn_delay=3.0,
             parameters=[{
                 'wheel_radius': 0.0325,
                 'track_width': 0.197,
                 'max_wheel_speed': 13.6,
                 'ticks_per_rev': 0.0,
             }]),
        Node(package='pdetector_base', executable='teleop', output='screen', respawn=True),
        Node(package='sllidar_ros2', executable='sllidar_node', output='screen', respawn=True, respawn_delay=3.0,
             parameters=[{
                 'channel_type': 'serial',
                 'serial_port': LIDAR_PORT,
                 'serial_baudrate': LIDAR_BAUDRATE,
                 'frame_id': 'laser',
                 'inverted': False,
                 'angle_compensate': True,
                 'scan_mode': 'Standard',
             }]),
        Node(package='tf2_ros', executable='static_transform_publisher', output='screen',
             arguments=['--x', LASER_X, '--y', '0.0', '--z', LASER_Z, '--yaw', LASER_YAW,
                        '--frame-id', 'base_link', '--child-frame-id', 'laser']),
    ])
