import numpy as np

NUM_BINS = 360
MIN_MARGIN = 0.15
MARGIN_RATIO = 0.05
GROUP_DIST = 0.5
MIN_POINTS = 2
MAX_SIZE = 1.0
RANGE_MIN = 0.05
RANGE_MAX = 12.0


class AutoLabeler:
    def __init__(self, numBins=NUM_BINS, minMargin=MIN_MARGIN, marginRatio=MARGIN_RATIO, groupDist=GROUP_DIST,
                 minPoints=MIN_POINTS, maxSize=MAX_SIZE, rangeMin=RANGE_MIN, rangeMax=RANGE_MAX):
        self.numBins = numBins
        self.minMargin = minMargin
        self.marginRatio = marginRatio
        self.groupDist = groupDist
        self.minPoints = minPoints
        self.maxSize = maxSize
        self.rangeMin = rangeMin
        self.rangeMax = rangeMax
        self.background = None

    def SetBackground(self, scans):
        readings = [[] for _ in range(self.numBins)]
        for scan in scans:
            ranges = np.asarray(scan.ranges, dtype=float)
            valid = self.Valid(ranges)
            for b, value in zip(self.Bins(scan.Angles())[valid], ranges[valid]): readings[b].append(value)

        median = np.array([np.median(values) if values else np.inf for values in readings])
        self.background = np.minimum(median, np.minimum(np.roll(median, 1), np.roll(median, -1)))

    def Label(self, scan):
        if self.background is None: raise RuntimeError("SetBackground must be called before Label")

        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.Angles()
        background = self.background[self.Bins(angles)]

        margin = np.maximum(self.minMargin, self.marginRatio * np.minimum(background, self.rangeMax))
        isForeground = self.Valid(ranges) & (background - ranges > margin)

        indices = np.flatnonzero(isForeground)
        points = np.column_stack((ranges[indices] * np.cos(angles[indices]), ranges[indices] * np.sin(angles[indices])))

        labels = []
        for group in self.Group(points):
            if len(group) < self.minPoints: continue

            size = np.hypot(*np.ptp(points[group], axis=0))
            if size > self.maxSize: continue

            labels.append(points[group].mean(axis=0))

        return np.array(labels, dtype=float).reshape(-1, 2), isForeground

    def Group(self, points):
        groupOf = np.full(len(points), -1)
        groups = []

        for start in range(len(points)):
            if groupOf[start] >= 0: continue

            groupOf[start] = len(groups)
            members = [start]
            toVisit = [start]
            while toVisit:
                i = toVisit.pop()
                distances = np.hypot(points[:, 0] - points[i, 0], points[:, 1] - points[i, 1])
                for j in np.flatnonzero((distances <= self.groupDist) & (groupOf < 0)):
                    groupOf[j] = len(groups)
                    members.append(j)
                    toVisit.append(j)

            groups.append(members)

        return groups

    def Bins(self, angles):
        wrapped = np.mod(angles + np.pi, 2 * np.pi)
        return np.minimum((wrapped / (2 * np.pi) * self.numBins).astype(int), self.numBins - 1)

    def Valid(self, ranges):
        return np.isfinite(ranges) & (ranges >= self.rangeMin) & (ranges <= self.rangeMax)
