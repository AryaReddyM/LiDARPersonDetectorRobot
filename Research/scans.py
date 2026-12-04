import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

DROW_NUM_POINTS = 450
DROW_ANGLE_INCREMENT = np.radians(0.5)
DROW_NO_READING = 29.9
SCAN_TOPIC = "/scan"


@dataclass
class Scan:
    ranges: np.ndarray
    angleMin: float
    angleIncrement: float
    timestamp: float

    def Angles(self):
        return self.angleMin + self.angleIncrement * np.arange(len(self.ranges))

    def IsFullCircle(self):
        return len(self.ranges) * self.angleIncrement >= 2 * np.pi - 1.5 * self.angleIncrement


def LoadDrow(csvPath):
    csvPath = Path(csvPath)
    data = np.loadtxt(csvPath, delimiter=",")
    angleMin = -0.5 * (DROW_NUM_POINTS - 1) * DROW_ANGLE_INCREMENT

    scans = []
    for row in data:
        ranges = row[2:].copy()
        ranges[ranges >= DROW_NO_READING] = np.inf
        scans.append(Scan(ranges, angleMin, DROW_ANGLE_INCREMENT, float(row[1])))

    indexOfSeq = {int(seq): i for i, seq in enumerate(data[:, 0])}
    labels = {}
    with open(csvPath.with_suffix(".wp")) as f:
        for line in f:
            seq, rest = line.split(",", 1)
            if int(seq) not in indexOfSeq: continue

            rangePhi = np.array(json.loads(rest), dtype=float).reshape(-1, 2)
            labels[indexOfSeq[int(seq)]] = np.column_stack((rangePhi[:, 0] * np.cos(rangePhi[:, 1]), rangePhi[:, 0] * np.sin(rangePhi[:, 1])))

    return scans, labels


def LoadRosbag(bagPath, topic=SCAN_TOPIC):
    scans = []
    with AnyReader([Path(bagPath)], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as reader:
        connections = [c for c in reader.connections if c.topic == topic]
        if not connections: raise ValueError(f"No {topic} topic in {bagPath}")

        for connection, _, rawData in reader.messages(connections=connections):
            msg = reader.deserialize(rawData, connection.msgtype)
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            scans.append(Scan(np.array(msg.ranges, dtype=float), float(msg.angle_min), float(msg.angle_increment), stamp))

    return scans


def LoadScans(path):
    if str(path).endswith(".csv"): return LoadDrow(path)[0]
    return LoadRosbag(path)
