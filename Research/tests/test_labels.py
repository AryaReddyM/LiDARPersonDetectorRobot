import numpy as np

from evaluate import Evaluator
from labels import AutoLabeler
from synthetic import MakeScan, Person

FURNITURE = [(2.0, 1.0, 0.5), (-2.0, -2.0, 0.015), (-2.4, -2.0, 0.015), (-2.0, -2.4, 0.015), (-2.4, -2.4, 0.015)]


def MakeLabeler(furniture=(), **scanArgs):
    labeler = AutoLabeler()
    labeler.SetBackground([MakeScan(furniture, noiseStd=0.01, seed=seed, **scanArgs) for seed in range(10)])
    return labeler


def Label(labeler, circles, seed=100, **scanArgs):
    return labeler.Label(MakeScan(circles, noiseStd=0.01, seed=seed, **scanArgs))[0]


def AssertLabelNear(labels, x, y, tolerance=0.15):
    distances = np.hypot(labels[:, 0] - x, labels[:, 1] - y)
    assert distances.min() <= tolerance, f"no label within {tolerance} m of ({x}, {y}): {labels}"


def TestEmptyRoomHasNoLabels():
    labeler = MakeLabeler()
    for seed in range(100, 120):
        assert len(Label(labeler, [], seed=seed)) == 0


def TestOnePerson():
    labels = Label(MakeLabeler(), Person(2.0, 0.0))
    assert len(labels) == 1
    AssertLabelNear(labels, 2.0, 0.0)


def TestTwoPeople():
    labels = Label(MakeLabeler(), Person(2.0, 0.0) + Person(-1.0, 2.0))
    assert len(labels) == 2
    AssertLabelNear(labels, 2.0, 0.0)
    AssertLabelNear(labels, -1.0, 2.0)


def TestFurnitureIsIgnored():
    labels = Label(MakeLabeler(FURNITURE), FURNITURE + Person(0.0, 2.5))
    assert len(labels) == 1
    AssertLabelNear(labels, 0.0, 2.5)


def TestPersonBehindSensor():
    labels = Label(MakeLabeler(), Person(-2.0, 0.0))
    assert len(labels) == 1
    AssertLabelNear(labels, -2.0, 0.0)


def TestPersonHalfAMeterFromWall():
    labels = Label(MakeLabeler(), Person(3.5, 0.0))
    assert len(labels) == 1
    AssertLabelNear(labels, 3.5, 0.0)


def TestDifferentPointCountThanBackground():
    labeler = MakeLabeler()
    for circles, expected in (([], 0), (Person(2.0, 1.0), 1)):
        scan = MakeScan(circles, noiseStd=0.01, seed=200, numPoints=493, angleMin=-np.pi + 0.004)
        assert len(labeler.Label(scan)[0]) == expected


def TestDropouts():
    labeler = MakeLabeler(dropoutRate=0.05)
    for seed in range(100, 110):
        assert len(Label(labeler, [], seed=seed, dropoutRate=0.05)) == 0
        assert len(Label(labeler, Person(2.0, -1.0), seed=seed, dropoutRate=0.05)) == 1


def TestFarPersonStillLabeled():
    labeler = MakeLabeler(roomHalfSize=10.0)
    for seed in range(100, 110):
        labels = Label(labeler, Person(8.0, 0.3), seed=seed, roomHalfSize=10.0)
        assert len(labels) == 1, f"seed {seed}: {labels}"


def TestLabelsMatchTruthOnRandomScenes():
    rng = np.random.default_rng(1)
    labeler = MakeLabeler(FURNITURE)
    evaluator = Evaluator(matchRadius=0.3)

    for seed in range(50):
        numPeople = rng.integers(1, 3)
        people = []
        while len(people) < numPeople:
            dist = rng.uniform(1.0, 3.5)
            angle = rng.uniform(-np.pi, np.pi)
            spot = (dist * np.cos(angle), dist * np.sin(angle))
            farFromPeople = all(np.hypot(spot[0] - x, spot[1] - y) > 1.0 for x, y in people)
            farFromFurniture = all(np.hypot(spot[0] - x, spot[1] - y) > r + 0.5 for x, y, r in FURNITURE)
            if farFromPeople and farFromFurniture: people.append(spot)

        circles = FURNITURE + [leg for x, y in people for leg in Person(x, y)]
        evaluator.AddScan(Label(labeler, circles, seed=1000 + seed), people)

    precision, recall = evaluator.PrecisionRecall()
    assert precision == 1.0, f"precision {precision:.2f}"
    assert recall >= 0.95, f"recall {recall:.2f}"
