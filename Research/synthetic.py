import numpy as np
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

from scans import SCAN_TOPIC, Scan

NUM_POINTS = 500
ANGLE_MIN = -np.pi
LEG_RADIUS = 0.06
SCAN_PERIOD = 0.1


def MakeScan(circles=(), roomHalfSize=4.0, noiseStd=0.0, seed=0, numPoints=NUM_POINTS, angleMin=ANGLE_MIN,
             dropoutRate=0.0, timestamp=0.0):
    angleIncrement = 2 * np.pi / numPoints
    angles = angleMin + angleIncrement * np.arange(numPoints)
    ranges = np.empty(numPoints)

    for i, angle in enumerate(angles):
        dirX = np.cos(angle)
        dirY = np.sin(angle)

        toXWall = roomHalfSize / abs(dirX) if abs(dirX) > 1e-9 else np.inf
        toYWall = roomHalfSize / abs(dirY) if abs(dirY) > 1e-9 else np.inf
        closest = min(toXWall, toYWall)

        for centerX, centerY, radius in circles:
            hit = RayHitsCircle(dirX, dirY, centerX, centerY, radius)
            if hit is not None and hit < closest: closest = hit

        ranges[i] = closest

    rng = np.random.default_rng(seed)
    if noiseStd > 0: ranges = ranges + rng.normal(0.0, noiseStd, numPoints)
    if dropoutRate > 0: ranges[rng.random(numPoints) < dropoutRate] = np.inf
    return Scan(ranges, angleMin, angleIncrement, timestamp)


def Person(x, y, legGap=0.25, legRadius=LEG_RADIUS):
    dist = np.hypot(x, y)
    sideX = -y / dist
    sideY = x / dist
    half = legGap / 2.0

    return [
        (x + sideX * half, y + sideY * half, legRadius),
        (x - sideX * half, y - sideY * half, legRadius),
    ]


def RayHitsCircle(dirX, dirY, centerX, centerY, radius):
    along = dirX * centerX + dirY * centerY
    disc = along * along - (centerX * centerX + centerY * centerY - radius * radius)
    if disc < 0: return None

    hit = along - np.sqrt(disc)
    return hit if hit > 0 else None


def WriteRosbag(bagPath, scans, topic=SCAN_TOPIC):
    typestore = get_typestore(Stores.ROS2_JAZZY)
    LaserScan = typestore.types["sensor_msgs/msg/LaserScan"]
    Header = typestore.types["std_msgs/msg/Header"]
    Time = typestore.types["builtin_interfaces/msg/Time"]

    with Writer(bagPath, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
        connection = writer.add_connection(topic, LaserScan.__msgtype__, typestore=typestore)
        for scan in scans:
            sec = int(scan.timestamp)
            nanosec = int(round((scan.timestamp - sec) * 1e9))
            ranges = np.asarray(scan.ranges, dtype=np.float32)
            msg = LaserScan(
                header=Header(stamp=Time(sec=sec, nanosec=nanosec), frame_id="laser"),
                angle_min=scan.angleMin,
                angle_max=scan.angleMin + scan.angleIncrement * (len(ranges) - 1),
                angle_increment=scan.angleIncrement,
                time_increment=0.0,
                scan_time=SCAN_PERIOD,
                range_min=0.05,
                range_max=12.0,
                ranges=ranges,
                intensities=np.zeros(0, dtype=np.float32),
            )
            writer.write(connection, sec * 1_000_000_000 + nanosec, typestore.serialize_cdr(msg, LaserScan.__msgtype__))
