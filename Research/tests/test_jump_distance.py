import numpy as np

from jump_distance import JumpDistanceDetector
from scans import Scan
from synthetic import MakeScan, Person

detector = JumpDistanceDetector()


def Detect(circles, **scanArgs):
    positions, confidences = detector.Detect(MakeScan(circles, **scanArgs))
    assert len(confidences) == len(positions)
    return positions


def AssertPersonNear(detections, x, y, tolerance=0.15):
    distances = np.hypot(detections[:, 0] - x, detections[:, 1] - y)
    assert distances.min() <= tolerance, f"no detection within {tolerance} m of ({x}, {y}): {detections}"


def TestEmptyRoomHasNoPeople():
    assert len(Detect([])) == 0


def TestOnePersonInFront():
    detections = Detect(Person(2.0, 0.0))
    assert len(detections) == 1
    AssertPersonNear(detections, 2.0, 0.0)


def TestPersonWithLegsTogether():
    detections = Detect(Person(2.0, 0.0, legGap=0.12))
    assert len(detections) == 1
    AssertPersonNear(detections, 2.0, 0.0)


def TestTwoPeople():
    detections = Detect(Person(2.0, 0.0) + Person(-1.0, 2.0))
    assert len(detections) == 2
    AssertPersonNear(detections, 2.0, 0.0)
    AssertPersonNear(detections, -1.0, 2.0)


def TestChairLegsAreNotPeople():
    chairLegs = [(2.0, 1.0, 0.015), (2.4, 1.0, 0.015), (2.0, 1.4, 0.015), (2.4, 1.4, 0.015)]
    assert len(Detect(chairLegs)) == 0


def TestPillarIsNotAPerson():
    assert len(Detect([(2.0, 1.0, 0.5)])) == 0


def TestLegBehindSensorStaysOneCluster():
    clusters = detector.FindClusters(MakeScan([(-2.0, 0.0, 0.06)]))
    legSized = [cluster for cluster in clusters if cluster.width < 0.2]
    assert len(legSized) == 1


def TestPersonWithSensorNoise():
    for seed in range(5):
        detections = Detect(Person(2.0, 0.0), noiseStd=0.01, seed=seed)
        assert len(detections) == 1, f"seed {seed}: {detections}"


def TestPartialScanDoesNotWrap():
    full = MakeScan(Person(2.0, 0.0))
    start = 125
    partial = Scan(full.ranges[start:start + 250], full.angleMin + start * full.angleIncrement, full.angleIncrement, 0.0)
    assert not partial.IsFullCircle()

    positions, _ = detector.Detect(partial)
    assert len(positions) == 1
    AssertPersonNear(positions, 2.0, 0.0)
