import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from evaluate import DistanceFromName, DetectionRates, EvaluateWindows, Evaluator, ReliableRange, TimeDetector
from jump_distance import JumpDistanceDetector
from synthetic import MakeScan, Person, WriteRosbag

RESEARCH_DIR = Path(__file__).parent.parent


def TestPerfectDetector():
    evaluator = Evaluator()
    evaluator.AddScan([[1.0, 0.0], [2.0, 1.0]], [[1.0, 0.0], [2.0, 1.0]])
    assert evaluator.PrecisionRecall() == (1.0, 1.0)


def TestThreeHitsOneMissOneFalseAlarm():
    evaluator = Evaluator()
    labels = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
    detections = [[1.1, 0.0], [2.0, 0.1], [3.0, -0.2], [0.0, 3.0]]
    evaluator.AddScan(detections, labels)
    assert evaluator.PrecisionRecall() == (0.75, 0.75)


def TestTooFarAwayIsNotAMatch():
    evaluator = Evaluator(matchRadius=0.5)
    evaluator.AddScan([[1.6, 0.0]], [[1.0, 0.0]])
    assert evaluator.PrecisionRecall() == (0.0, 0.0)


def TestTwoDetectionsOnOnePersonCountOnce():
    evaluator = Evaluator()
    evaluator.AddScan([[1.0, 0.0], [1.1, 0.0]], [[1.0, 0.0]], confidences=[0.6, 0.9])
    assert evaluator.PrecisionRecall() == (0.5, 1.0)
    assert evaluator.results[1] == (0.9, True)


def TestOneDetectionBetweenTwoPeopleMatchesOne():
    evaluator = Evaluator()
    evaluator.AddScan([[1.0, 0.0]], [[1.0, 0.2], [1.0, -0.3]])
    assert evaluator.PrecisionRecall() == (1.0, 0.5)


def TestTotalsAddUpOverScans():
    evaluator = Evaluator()
    evaluator.AddScan([[1.0, 0.0]], [[1.0, 0.0]])
    evaluator.AddScan([], [[2.0, 0.0]])
    evaluator.AddScan([[3.0, 0.0]], [])
    assert evaluator.PrecisionRecall() == (0.5, 0.5)
    assert evaluator.numScans == 3


def TestThresholdDropsLowConfidence():
    evaluator = Evaluator()
    evaluator.AddScan([[1.0, 0.0], [5.0, 5.0]], [[1.0, 0.0]], confidences=[0.9, 0.2])
    assert evaluator.PrecisionRecall(threshold=0.0) == (0.5, 1.0)
    assert evaluator.PrecisionRecall(threshold=0.5) == (1.0, 1.0)


def TestAveragePrecisionKnownAnswer():
    evaluator = Evaluator()
    labels = [[1.0, 0.0], [2.0, 0.0]]
    detections = [[1.0, 0.0], [5.0, 5.0], [2.0, 0.0]]
    evaluator.AddScan(detections, labels, confidences=[0.9, 0.8, 0.7])
    assert evaluator.AveragePrecision() == pytest.approx(0.5 * 1.0 + 0.5 * 2 / 3)


def TestSameConfidenceGivesOneCurvePoint():
    evaluator = Evaluator()
    evaluator.AddScan([[1.0, 0.0], [5.0, 5.0]], [[1.0, 0.0], [2.0, 0.0]])
    confidences, precision, recall = evaluator.Curve()
    assert len(confidences) == 1
    assert (precision[0], recall[0]) == (0.5, 0.5)


def TestJumpDistanceOnRandomScenes():
    rng = np.random.default_rng(0)
    detector = JumpDistanceDetector()
    evaluator = Evaluator()

    for seed in range(50):
        numPeople = rng.integers(1, 3)
        people = []
        while len(people) < numPeople:
            dist = rng.uniform(1.0, 3.5)
            angle = rng.uniform(-np.pi, np.pi)
            spot = (dist * np.cos(angle), dist * np.sin(angle))
            if all(np.hypot(spot[0] - x, spot[1] - y) > 1.0 for x, y in people): people.append(spot)

        circles = [leg for x, y in people for leg in Person(x, y)]
        positions, confidences = detector.Detect(MakeScan(circles, noiseStd=0.01, seed=seed))
        evaluator.AddScan(positions, people, confidences)

    precision, recall = evaluator.PrecisionRecall()
    assert precision >= 0.9, f"precision {precision:.2f}"
    assert recall >= 0.9, f"recall {recall:.2f}"


def TestDistanceFromName():
    assert DistanceFromName("range_3m") == 3.0
    assert DistanceFromName("/home/x/recordings/range_2.5m") == 2.5
    assert DistanceFromName("background") is None
    assert DistanceFromName("walk_3m_long") is None


def TestReliableRange():
    assert ReliableRange({1.0: 1.0, 2.0: 0.9, 3.0: 0.8, 4.0: 0.5, 5.0: 0.9}) == 3.0
    assert ReliableRange({1.0: 0.5, 2.0: 1.0}) == 0.0


def TestDetectionRatesOnFakeRangeSessions():
    sessions = {}
    for distance in (1.0, 2.0, 3.0):
        sessions[distance] = [MakeScan(Person(distance, 0.0), roomHalfSize=10.0, noiseStd=0.01, seed=s) for s in range(5)]
    sessions[4.0] = [MakeScan([], roomHalfSize=10.0, noiseStd=0.01, seed=s) for s in range(5)]

    rates = DetectionRates(JumpDistanceDetector(), sessions)
    assert rates == {1.0: 1.0, 2.0: 1.0, 3.0: 1.0, 4.0: 0.0}
    assert ReliableRange(rates) == 3.0


def TestTimeDetector():
    scans = [MakeScan(Person(2.0, 0.0), seed=s) for s in range(20)]
    meanMs, maxMs, count = TimeDetector(JumpDistanceDetector(), scans, numScans=10, warmupScans=5)
    assert count == 10
    assert 0.0 < meanMs <= maxMs


def RunEvaluate(*args):
    result = subprocess.run([sys.executable, str(RESEARCH_DIR / "evaluate.py"), *map(str, args)], capture_output=True, text=True, cwd=RESEARCH_DIR)
    assert result.returncode == 0, result.stderr
    return result.stdout


def TestCommandLineModesOnFakeBags(tmp_path):
    WriteRosbag(tmp_path / "background", [MakeScan(noiseStd=0.01, seed=s, timestamp=0.1 * s) for s in range(10)])
    WriteRosbag(tmp_path / "walk", [MakeScan(Person(2.0, 0.5 * s - 1.0), noiseStd=0.01, seed=100 + s, timestamp=0.1 * s) for s in range(5)])
    for distance in (1, 2, 3):
        WriteRosbag(tmp_path / "range" / f"range_{distance}m", [MakeScan(Person(distance, 0.0), noiseStd=0.01, seed=s) for s in range(5)])

    labelsOutput = RunEvaluate("labels", tmp_path / "background", tmp_path / "walk", "--detector", "jump")
    assert "radius 0.5 m: precision 1.000  recall 1.000" in labelsOutput

    rangeOutput = RunEvaluate("range", tmp_path / "range", "--detector", "jump")
    assert "reliable range (all distances up to it at least 80%): 3.0 m" in rangeOutput

    timingOutput = RunEvaluate("timing", tmp_path / "walk", "--detector", "jump", "--scans", "3")
    assert "jump: mean" in timingOutput
    assert "over 3 scans" in timingOutput


class CountingDetector:
    def __init__(self):
        self.resets = 0
        self.seen = []

    def Reset(self):
        self.resets += 1

    def Detect(self, scan):
        self.seen.append(scan.timestamp)
        return np.zeros((0, 2)), np.zeros(0)


def TestEvaluateWindowsUsesContextBeforeEachLabel():
    scans = [MakeScan(timestamp=float(i)) for i in range(30)]
    labels = {i: np.zeros((0, 2)) for i in (3, 12, 17, 25)}
    detector = CountingDetector()
    evaluator = Evaluator()

    EvaluateWindows(detector, scans, labels, [evaluator], every=2, contextScans=5)

    assert detector.resets == 2
    assert detector.seen == [0.0, 1.0, 2.0, 3.0, 13.0, 14.0, 15.0, 16.0, 17.0]
    assert evaluator.numScans == 2
