import numpy as np
import pytest

from drspaam import DEFAULT_CHECKPOINT, DrSpaamDetector
from scans import Scan
from synthetic import MakeScan, Person

pytestmark = pytest.mark.skipif(not DEFAULT_CHECKPOINT.exists(), reason="DR-SPAAM checkpoint not downloaded")

CONFIDENCE_THRESHOLD = 0.5


def Confident(positions, confidences):
    return positions[confidences >= CONFIDENCE_THRESHOLD]


def RunScans(detector, scans):
    for scan in scans: positions, confidences = detector.Detect(scan)
    return Confident(positions, confidences)


def AssertPersonNear(detections, x, y, tolerance=0.3):
    assert len(detections) > 0, "no detections"
    distances = np.hypot(detections[:, 0] - x, detections[:, 1] - y)
    assert distances.min() <= tolerance, f"no detection within {tolerance} m of ({x}, {y}): {detections}"


def TestPersonInFront():
    detections = RunScans(DrSpaamDetector(), [MakeScan(Person(2.0, 0.0), noiseStd=0.01, seed=s) for s in range(5)])
    assert len(detections) == 1
    AssertPersonNear(detections, 2.0, 0.0)


def TestPersonToTheLeftIsOnTheLeft():
    detections = RunScans(DrSpaamDetector(), [MakeScan(Person(0.0, 2.0), noiseStd=0.01, seed=s) for s in range(5)])
    assert len(detections) == 1
    AssertPersonNear(detections, 0.0, 2.0)


def TestEmptyRoom():
    detections = RunScans(DrSpaamDetector(), [MakeScan([], noiseStd=0.01, seed=s) for s in range(5)])
    assert len(detections) == 0


def TestPointCountChangesBetweenScans():
    detector = DrSpaamDetector()
    scans = [MakeScan(Person(2.0, 1.0), noiseStd=0.01, seed=s, numPoints=n) for s, n in enumerate((500, 497, 503, 499, 501))]
    AssertPersonNear(RunScans(detector, scans), 2.0, 1.0)


def TestPartialScanNotCenteredOnZero():
    scans = []
    for s in range(5):
        full = MakeScan(Person(0.0, 2.0), noiseStd=0.01, seed=s)
        start = 250
        scans.append(Scan(full.ranges[start:start + 250], full.angleMin + start * full.angleIncrement, full.angleIncrement, 0.0))
    assert not scans[0].IsFullCircle()

    AssertPersonNear(RunScans(DrSpaamDetector(), scans), 0.0, 2.0)


def TestResetForgetsPreviousScans():
    detector = DrSpaamDetector()
    RunScans(detector, [MakeScan(Person(2.0, 0.0), seed=s) for s in range(3)])
    detector.Reset()
    assert detector.detector is None
