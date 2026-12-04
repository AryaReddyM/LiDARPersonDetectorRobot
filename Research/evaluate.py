import argparse
import re
import time
from pathlib import Path

import numpy as np

from drspaam import DrSpaamDetector
from jump_distance import JumpDistanceDetector
from labels import AutoLabeler
from scans import LoadDrow, LoadScans

MATCH_RADIUS = 0.5
STRICT_MATCH_RADIUS = 0.3
CONFIDENCE_THRESHOLD = 0.5
RELIABLE_RATE = 0.8
TIMING_SCANS = 500
WARMUP_SCANS = 5
DROW_RANGE_MAX = 29.0
SHOW_DETECTIONS = 3
DROW_CONTEXT_SCANS = 10
DROW_EVERY = 4
DEFAULT_DROW_DIR = Path(__file__).parent / "data" / "DROWv2-data" / "test"
RANGE_SESSION_NAME = re.compile(r"^range_(\d+(?:\.\d+)?)m$")
DETECTOR_NAMES = ["jump", "drspaam"]


class Evaluator:
    def __init__(self, matchRadius=MATCH_RADIUS):
        self.matchRadius = matchRadius
        self.results = []
        self.numLabels = 0
        self.numScans = 0

    def AddScan(self, detections, labels, confidences=None):
        detections = np.asarray(detections, dtype=float).reshape(-1, 2)
        labels = np.asarray(labels, dtype=float).reshape(-1, 2)
        if confidences is None: confidences = np.ones(len(detections))
        confidences = np.asarray(confidences, dtype=float)

        isHit = self.MatchScan(detections, labels, confidences)
        self.results += list(zip(confidences, isHit))
        self.numLabels += len(labels)
        self.numScans += 1

    def MatchScan(self, detections, labels, confidences):
        isHit = np.zeros(len(detections), dtype=bool)
        if len(labels) == 0: return isHit

        taken = np.zeros(len(labels), dtype=bool)
        for i in np.argsort(-confidences, kind="stable"):
            distances = np.hypot(labels[:, 0] - detections[i, 0], labels[:, 1] - detections[i, 1])
            distances[taken] = np.inf

            nearest = np.argmin(distances)
            if distances[nearest] > self.matchRadius: continue

            taken[nearest] = True
            isHit[i] = True

        return isHit

    def PrecisionRecall(self, threshold=0.0):
        kept = [hit for confidence, hit in self.results if confidence >= threshold]
        truePositives = sum(kept)

        precision = truePositives / len(kept) if kept else float("nan")
        recall = truePositives / self.numLabels if self.numLabels > 0 else float("nan")
        return precision, recall

    def Curve(self):
        if not self.results or self.numLabels == 0: return np.array([]), np.array([]), np.array([])

        confidences = np.array([confidence for confidence, _ in self.results])
        isHit = np.array([hit for _, hit in self.results])

        order = np.argsort(-confidences, kind="stable")
        confidences = confidences[order]
        isHit = isHit[order]

        truePositives = np.cumsum(isHit)
        falsePositives = np.cumsum(~isHit)
        precision = truePositives / (truePositives + falsePositives)
        recall = truePositives / self.numLabels

        lastOfEachConfidence = np.append(confidences[1:] != confidences[:-1], True)
        return confidences[lastOfEachConfidence], precision[lastOfEachConfidence], recall[lastOfEachConfidence]

    def AveragePrecision(self):
        _, precision, recall = self.Curve()
        if len(recall) == 0: return 0.0

        bestPrecisionFromHere = np.maximum.accumulate(precision[::-1])[::-1]
        recallSteps = np.diff(np.concatenate(([0.0], recall)))
        return float(np.sum(recallSteps * bestPrecisionFromHere))


def MakeDetector(name, rangeMax=None):
    if name == "drspaam": return DrSpaamDetector()
    if rangeMax is None: return JumpDistanceDetector()
    return JumpDistanceDetector(rangeMax=rangeMax)


def DetectorNames(choice):
    return DETECTOR_NAMES if choice == "both" else [choice]


def EvaluateSequence(detector, scans, labels, evaluators, shown=None):
    detector.Reset()
    for i, scan in enumerate(scans):
        positions, confidences = detector.Detect(scan)
        if i not in labels: continue

        for evaluator in evaluators: evaluator.AddScan(positions, labels[i], confidences)

        if shown is not None and len(shown) < SHOW_DETECTIONS and len(labels[i]) > 0:
            shown.append((i, labels[i], positions[confidences >= CONFIDENCE_THRESHOLD], confidences[confidences >= CONFIDENCE_THRESHOLD]))


def EvaluateWindows(detector, scans, labels, evaluators, every=DROW_EVERY, contextScans=DROW_CONTEXT_SCANS, shown=None):
    for index in sorted(labels)[::every]:
        detector.Reset()
        for scan in scans[max(0, index - contextScans + 1):index]: detector.Detect(scan)
        positions, confidences = detector.Detect(scans[index])

        for evaluator in evaluators: evaluator.AddScan(positions, labels[index], confidences)

        if shown is not None and len(shown) < SHOW_DETECTIONS and len(labels[index]) > 0:
            keep = confidences >= CONFIDENCE_THRESHOLD
            shown.append((index, labels[index], positions[keep], confidences[keep]))


def PrintResults(name, evaluators):
    print(f"{name}: {evaluators[0].numScans} labeled scans, {evaluators[0].numLabels} labels")
    for evaluator in evaluators:
        precision, recall = evaluator.PrecisionRecall(CONFIDENCE_THRESHOLD)
        line = f"  radius {evaluator.matchRadius} m: precision {precision:.3f}  recall {recall:.3f}"
        if name == "drspaam": line += f"  AP {evaluator.AveragePrecision():.3f}"
        print(line)


def PrintShown(shown):
    for index, labels, positions, confidences in shown:
        print(f"  scan {index}: labels {np.round(labels, 2).tolist()}")
        print(f"           detections {np.round(positions, 2).tolist()}  confidence {np.round(confidences, 2).tolist()}")


def RunDrow(dataDir, detectorNames, every=DROW_EVERY):
    files = sorted(Path(dataDir).glob("*.csv"))
    if not files: raise SystemExit(f"No DROW .csv files in {dataDir}")
    sequences = [LoadDrow(f) for f in files]
    print(f"DROW: {len(files)} sequences, {sum(len(s) for s, _ in sequences)} scans, "
          f"{sum(len(l) for _, l in sequences)} labeled; scoring every {every} labeled scan(s) with {DROW_CONTEXT_SCANS} scans of context", flush=True)

    for name in detectorNames:
        detector = MakeDetector(name, rangeMax=DROW_RANGE_MAX)
        evaluators = [Evaluator(MATCH_RADIUS), Evaluator(STRICT_MATCH_RADIUS)]
        shown = []

        start = time.perf_counter()
        for scans, labels in sequences: EvaluateWindows(detector, scans, labels, evaluators, every, shown=shown)

        PrintResults(name, evaluators)
        PrintShown(shown)
        print(f"  took {time.perf_counter() - start:.0f} s", flush=True)


def RunLabels(backgroundPath, sessionPaths, detectorNames):
    labeler = AutoLabeler()
    labeler.SetBackground(LoadScans(backgroundPath))

    sessions = []
    for path in sessionPaths:
        scans = LoadScans(path)
        sessions.append((scans, {i: labeler.Label(scan)[0] for i, scan in enumerate(scans)}))

    for name in detectorNames:
        detector = MakeDetector(name)
        evaluators = [Evaluator(MATCH_RADIUS), Evaluator(STRICT_MATCH_RADIUS)]
        for scans, labels in sessions: EvaluateSequence(detector, scans, labels, evaluators)
        PrintResults(name, evaluators)


def DistanceFromName(path):
    match = RANGE_SESSION_NAME.match(Path(path).name)
    return float(match.group(1)) if match else None


def DetectionRates(detector, sessions, matchRadius=MATCH_RADIUS, threshold=CONFIDENCE_THRESHOLD):
    rates = {}
    for distance in sorted(sessions):
        scans = sessions[distance]
        detector.Reset()

        hits = 0
        for scan in scans:
            positions, confidences = detector.Detect(scan)
            positions = positions[confidences >= threshold]
            if len(positions) and np.hypot(positions[:, 0] - distance, positions[:, 1]).min() <= matchRadius: hits += 1

        rates[distance] = hits / len(scans) if scans else float("nan")

    return rates


def ReliableRange(rates, reliableRate=RELIABLE_RATE):
    reliable = 0.0
    for distance in sorted(rates):
        if not rates[distance] >= reliableRate: break
        reliable = distance

    return reliable


def RunRange(folder, detectorNames):
    sessions = {}
    for path in sorted(Path(folder).iterdir()):
        distance = DistanceFromName(path)
        if distance is not None: sessions[distance] = LoadScans(path)
    if not sessions: raise SystemExit(f"No range_<distance>m recordings in {folder}")

    for name in detectorNames:
        rates = DetectionRates(MakeDetector(name), sessions)
        print(f"{name}:")
        for distance, rate in rates.items():
            print(f"  {distance:4.1f} m  {rate:6.1%}  ({len(sessions[distance])} scans)")
        print(f"  reliable range (all distances up to it at least {RELIABLE_RATE:.0%}): {ReliableRange(rates):.1f} m")


def TimeDetector(detector, scans, numScans=TIMING_SCANS, warmupScans=WARMUP_SCANS):
    if not scans: raise ValueError("No scans to time")

    detector.Reset()
    for i in range(warmupScans): detector.Detect(scans[i % len(scans)])

    timesMs = []
    for scan in (scans[(warmupScans + i) % len(scans)] for i in range(numScans)):
        start = time.perf_counter()
        detector.Detect(scan)
        timesMs.append((time.perf_counter() - start) * 1000.0)

    return float(np.mean(timesMs)), float(np.max(timesMs)), len(timesMs)


def RunTiming(source, detectorNames, numScans):
    scans = LoadScans(source)
    for name in detectorNames:
        meanMs, maxMs, count = TimeDetector(MakeDetector(name), scans, numScans)
        print(f"{name}: mean {meanMs:.2f} ms, max {maxMs:.2f} ms per scan over {count} scans")


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)

    drowMode = modes.add_parser("drow")
    drowMode.add_argument("--data", default=str(DEFAULT_DROW_DIR))
    drowMode.add_argument("--every", type=int, default=DROW_EVERY)

    labelsMode = modes.add_parser("labels")
    labelsMode.add_argument("background")
    labelsMode.add_argument("sessions", nargs="+")

    rangeMode = modes.add_parser("range")
    rangeMode.add_argument("folder")

    timingMode = modes.add_parser("timing")
    timingMode.add_argument("source")
    timingMode.add_argument("--scans", type=int, default=TIMING_SCANS)

    for mode in (drowMode, labelsMode, rangeMode, timingMode):
        mode.add_argument("--detector", choices=DETECTOR_NAMES + ["both"], default="both")

    args = parser.parse_args()
    names = DetectorNames(args.detector)

    if args.mode == "drow": RunDrow(args.data, names, args.every)
    elif args.mode == "labels": RunLabels(args.background, args.sessions, names)
    elif args.mode == "range": RunRange(args.folder, names)
    elif args.mode == "timing": RunTiming(args.source, names, args.scans)


if __name__ == "__main__":
    main()
