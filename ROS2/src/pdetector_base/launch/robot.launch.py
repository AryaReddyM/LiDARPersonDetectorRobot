from launch import LaunchDescription
from launch_ros.actions import Node

LIDAR_PORT = '/dev/serial/by-id/usb-Silicon_Labs_CP2102N_USB_to_UART_Bridge_Controller_ea430dbbad31f111a5838c5f30d20014-if00-port0'
LIDAR_BAUDRATE = 460800
LASER_X = '0.078566'
LASER_Z = '0.275'
LASER_YAW = '0.0'

def generate_launch_description():
    return LaunchDescription([
        Node(package='pdetector_base', executable='esp_comms', output='screen', respawn=True, respawn_delay=3.0,
             parameters=[{
                 'wheel_radius': 0.0325,
                 'track_width': 0.1926,
                 'max_wheel_speed': 13.6,
                 'ticks_per_rev': 1980.0,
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
