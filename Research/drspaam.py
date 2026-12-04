from pathlib import Path

import numpy as np
from dr_spaam.detector import Detector

DEFAULT_CHECKPOINT = Path(__file__).parent / "checkpoints" / "ckpt_jrdb_ann_dr_spaam_e20.pth"
NO_READING = 29.99
RANGE_MIN = 0.05


class DrSpaamDetector:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, model="DR-SPAAM", stride=1):
        self.checkpoint = str(checkpoint)
        self.model = model
        self.stride = stride
        self.Reset()

    def Reset(self):
        self.detector = None
        self.gridAngles = None
        self.center = 0.0
        self.panoramic = False

    def Detect(self, scan):
        if self.detector is None: self.Setup(scan)

        positions, confidences, _ = self.detector(self.Resample(scan))
        positions = np.asarray(positions, dtype=float).reshape(-1, 2)

        cosCenter = np.cos(self.center)
        sinCenter = np.sin(self.center)
        rotated = np.column_stack((
            positions[:, 0] * cosCenter - positions[:, 1] * sinCenter,
            positions[:, 0] * sinCenter + positions[:, 1] * cosCenter,
        ))
        return rotated, np.asarray(confidences, dtype=float)

    def Setup(self, scan):
        numPoints = len(scan.ranges)
        self.panoramic = scan.IsFullCircle()

        if self.panoramic:
            fovDeg = 360.0
            self.center = scan.angleMin + np.pi
        else:
            fovDeg = np.degrees((numPoints - 1) * scan.angleIncrement)
            self.center = scan.angleMin + 0.5 * (numPoints - 1) * scan.angleIncrement

        halfFov = 0.5 * np.radians(fovDeg)
        self.gridAngles = self.center + np.linspace(-halfFov, halfFov, numPoints)

        self.detector = Detector(self.checkpoint, model=self.model, gpu=False, stride=self.stride, panoramic_scan=self.panoramic)
        self.detector.set_laser_fov(fovDeg)

    def Resample(self, scan):
        n = len(scan.ranges)
        index = np.rint((self.gridAngles - scan.angleMin) / scan.angleIncrement).astype(int)
        index = np.mod(index, n) if self.panoramic else np.clip(index, 0, n - 1)

        ranges = np.asarray(scan.ranges, dtype=np.float32)[index]
        ranges[~np.isfinite(ranges) | (ranges < RANGE_MIN)] = NO_READING
        return np.minimum(ranges, NO_READING)
