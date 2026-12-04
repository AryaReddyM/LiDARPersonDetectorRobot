import numpy as np
import pytest

from scans import DROW_ANGLE_INCREMENT, DROW_NUM_POINTS, LoadDrow, LoadRosbag, LoadScans
from synthetic import MakeScan, Person, WriteRosbag


def WriteFakeDrow(folder):
    rows = []
    for seq, stamp in ((100, 1.0), (101, 1.05), (102, 1.15)):
        ranges = np.full(DROW_NUM_POINTS, 5.0)
        ranges[0] = 29.99
        rows.append(f"{seq},{stamp}," + ",".join(f"{r:.2f}" for r in ranges))
    (folder / "seq.bag.csv").write_text("\n".join(rows) + "\n")
    (folder / "seq.bag.wp").write_text("100,[]\n102,[[2.0, 0.1], [3.0, -0.5]]\n")
    return folder / "seq.bag.csv"


def TestDrowScansHaveDrowGeometry(tmp_path):
    scans, _ = LoadDrow(WriteFakeDrow(tmp_path))
    assert len(scans) == 3
    assert scans[0].angleIncrement == pytest.approx(DROW_ANGLE_INCREMENT)
    assert scans[0].Angles()[0] == pytest.approx(-scans[0].Angles()[-1])
    assert np.degrees(scans[0].Angles()[-1] - scans[0].Angles()[0]) == pytest.approx(224.5)
    assert not scans[0].IsFullCircle()
    assert scans[1].timestamp == pytest.approx(1.05)


def TestDrowNoReadingBecomesInf(tmp_path):
    scans, _ = LoadDrow(WriteFakeDrow(tmp_path))
    assert np.isinf(scans[0].ranges[0])
    assert scans[0].ranges[1] == pytest.approx(5.0)


def TestDrowLabelsAreXyByScanIndex(tmp_path):
    _, labels = LoadDrow(WriteFakeDrow(tmp_path))
    assert sorted(labels) == [0, 2]
    assert len(labels[0]) == 0
    assert labels[2][0] == pytest.approx([2.0 * np.cos(0.1), 2.0 * np.sin(0.1)])
    assert labels[2][1] == pytest.approx([3.0 * np.cos(-0.5), 3.0 * np.sin(-0.5)])


def TestRosbagRoundTrip(tmp_path):
    written = [MakeScan(Person(2.0, 0.0), noiseStd=0.01, seed=i, timestamp=100.0 + 0.1 * i) for i in range(5)]
    written[0].ranges[3] = np.inf
    WriteRosbag(tmp_path / "bag", written)

    loaded = LoadRosbag(tmp_path / "bag")
    assert len(loaded) == 5
    for before, after in zip(written, loaded):
        assert after.ranges == pytest.approx(before.ranges, rel=1e-6)
        assert after.angleMin == pytest.approx(before.angleMin, rel=1e-6)
        assert after.angleIncrement == pytest.approx(before.angleIncrement, rel=1e-6)
        assert after.timestamp == pytest.approx(before.timestamp, abs=1e-6)
    assert after.IsFullCircle()


def TestLoadScansPicksLoader(tmp_path):
    assert len(LoadScans(WriteFakeDrow(tmp_path))) == 3
    WriteRosbag(tmp_path / "bag", [MakeScan()])
    assert len(LoadScans(tmp_path / "bag")) == 1


def TestRosbagWithoutScanTopicFails(tmp_path):
    WriteRosbag(tmp_path / "bag", [MakeScan()], topic="/other")
    with pytest.raises(ValueError):
        LoadRosbag(tmp_path / "bag")
