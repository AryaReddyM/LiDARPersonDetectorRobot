from dataclasses import dataclass

import numpy as np

BASE_GAP = 0.10
GAP_SCALE = 2.0
MIN_POINTS = 2
LEG_MIN_WIDTH = 0.05
LEG_MAX_WIDTH = 0.18
PAIR_MIN_DIST = 0.10
PAIR_MAX_DIST = 0.40
MERGED_MIN_WIDTH = 0.18
MERGED_MAX_WIDTH = 0.50
RANGE_MIN = 0.05
RANGE_MAX = 12.0


@dataclass
class Cluster:
    center: np.ndarray
    width: float
    numPoints: int
    inFront: bool


class JumpDistanceDetector:
    def __init__(self, baseGap=BASE_GAP, gapScale=GAP_SCALE, minPoints=MIN_POINTS, legMinWidth=LEG_MIN_WIDTH,
                 legMaxWidth=LEG_MAX_WIDTH, pairMinDist=PAIR_MIN_DIST, pairMaxDist=PAIR_MAX_DIST,
                 mergedMinWidth=MERGED_MIN_WIDTH, mergedMaxWidth=MERGED_MAX_WIDTH, rangeMin=RANGE_MIN, rangeMax=RANGE_MAX):
        self.baseGap = baseGap
        self.gapScale = gapScale
        self.minPoints = minPoints
        self.legMinWidth = legMinWidth
        self.legMaxWidth = legMaxWidth
        self.pairMinDist = pairMinDist
        self.pairMaxDist = pairMaxDist
        self.mergedMinWidth = mergedMinWidth
        self.mergedMaxWidth = mergedMaxWidth
        self.rangeMin = rangeMin
        self.rangeMax = rangeMax

    def Reset(self):
        pass

    def Detect(self, scan):
        legs = []
        people = []

        for cluster in self.FindClusters(scan):
            if cluster.numPoints < self.minPoints or not cluster.inFront: continue

            if self.legMinWidth <= cluster.width <= self.legMaxWidth:
                legs.append(cluster.center)
            elif self.mergedMinWidth < cluster.width <= self.mergedMaxWidth:
                people.append(cluster.center)

        people += self.PairLegs(legs)
        positions = np.array(people, dtype=float).reshape(-1, 2)
        return positions, np.ones(len(positions))

    def FindClusters(self, scan):
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.Angles()
        valid = np.isfinite(ranges) & (ranges >= self.rangeMin) & (ranges <= self.rangeMax)
        fullCircle = scan.IsFullCircle()

        r = ranges[valid]
        xy = np.column_stack((r * np.cos(angles[valid]), r * np.sin(angles[valid])))
        n = len(xy)
        if n == 0: return []

        groups = []
        current = [0]
        for i in range(1, n):
            if self.IsNeighbor(xy, r, i - 1, i, scan.angleIncrement):
                current.append(i)
            else:
                groups.append(current)
                current = [i]
        groups.append(current)

        if fullCircle and len(groups) > 1 and self.IsNeighbor(xy, r, n - 1, 0, scan.angleIncrement):
            groups[0] = groups[-1] + groups[0]
            groups.pop()

        clusters = []
        for indices in groups:
            points = xy[indices]
            first = indices[0]
            last = indices[-1]

            spacing = r[indices].mean() * scan.angleIncrement
            width = float(np.linalg.norm(points[-1] - points[0])) + spacing

            inFront = len(groups) > 1
            if first > 0 or fullCircle: inFront &= r[(first - 1) % n] > r[first]
            if last < n - 1 or fullCircle: inFront &= r[(last + 1) % n] > r[last]

            clusters.append(Cluster(points.mean(axis=0), width, len(indices), bool(inFront)))

        return clusters

    def IsNeighbor(self, xy, r, i, j, angleIncrement):
        spacing = max(r[i], r[j]) * angleIncrement
        threshold = max(self.baseGap, self.gapScale * spacing)
        return np.linalg.norm(xy[i] - xy[j]) <= threshold

    def PairLegs(self, legs):
        candidates = []
        for i in range(len(legs)):
            for j in range(i + 1, len(legs)):
                dist = np.linalg.norm(legs[i] - legs[j])
                if self.pairMinDist <= dist <= self.pairMaxDist: candidates.append((dist, i, j))
        candidates.sort()

        used = set()
        people = []
        for _, i, j in candidates:
            if i in used or j in used: continue

            used.update((i, j))
            people.append((legs[i] + legs[j]) / 2.0)

        return people
