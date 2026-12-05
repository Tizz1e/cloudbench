"""Compare decoded XYZ+tag records against a fused map in the same frame."""

import argparse
import csv
import math
import struct
import sys
from collections import Counter, defaultdict, deque
from itertools import product
from pathlib import Path


XYZ_TAG = struct.Struct('<fffB')
LIVOX_TAG = struct.Struct('<fff5xBx')
NEIGHBORS = tuple(product((-1, 0, 1), repeat=3))


def load_points(path, stride):
    record = {13: XYZ_TAG, 19: LIVOX_TAG}[stride]
    data = path.read_bytes()
    if len(data) % record.size:
        raise ValueError(f'{path}: incomplete {record.size}-byte record')
    points = list(record.iter_unpack(data))
    if any(not all(map(math.isfinite, point[:3])) for point in points):
        raise ValueError(f'{path}: nonfinite XYZ')
    return points


def match_distances(reference, received, tolerance):
    def cell(point):
        return tuple(math.floor(value / tolerance) for value in point[:3])

    cells = defaultdict(list)
    for index, point in enumerate(received):
        cells[(*cell(point), point[3])].append(index)

    def candidates(index):
        x, y, z = cell(reference[index])
        point = reference[index]
        nearby = []
        for dx, dy, dz in NEIGHBORS:
            for other in cells.get((x + dx, y + dy, z + dz, point[3]), ()):
                distance = math.dist(point[:3], received[other][:3])
                if distance <= tolerance:
                    nearby.append((distance, other))
        return sorted(nearby)

    # An augmenting path can reassign an earlier match to resolve a conflict.
    # This maximizes the pair count. Distances order candidates per point.
    matches = [-1] * len(reference)
    owners = [-1] * len(received)
    for index in range(len(reference)):
        queue = deque([index])
        path = {}
        while queue:
            current = queue.popleft()
            for _, other in candidates(current):
                if other in path:
                    continue
                path[other] = current
                if owners[other] == -1:
                    break
                queue.append(owners[other])
            else:
                continue

            while other != -1:
                current = path[other]
                owners[other] = current
                matches[current], other = other, matches[current]
            break

    return [math.dist(reference[index][:3], received[other][:3])
            for index, other in enumerate(matches) if other != -1]


def compare(reference, received, tolerance):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('tolerance must be finite and nonnegative')
    exact = tolerance < 2**-149  # Smallest positive float32 spacing.
    matched, shifted, rmse, largest = 0, 0, 0.0, 0.0
    if exact or len(reference) == len(received):
        received_counts = Counter(received)
        matched = sum(min(count, received_counts.get(point, 0))
                      for point, count in Counter(reference).items())
        del received_counts
    if not exact and not (matched == len(reference) == len(received)):
        distances = match_distances(reference, received, tolerance)
        matched = len(distances)
        shifted = sum(distance > 0 for distance in distances)
        if matched:
            rmse = math.sqrt(math.fsum(d * d for d in distances) / matched)
        largest = max(distances, default=0.0)
    return {
        'reference': len(reference), 'received': len(received), 'matched': matched,
        'missing': len(reference) - matched, 'extra': len(received) - matched,
        'shifted': shifted, 'matched_rmse_m': rmse, 'max_shift_m': largest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('received', type=Path)
    parser.add_argument('--reference-stride', type=int, choices=(13, 19), default=13)
    parser.add_argument('--tolerance-m', type=float, default=0.0)
    args = parser.parse_args()
    try:
        result = compare(load_points(args.reference, args.reference_stride),
                         load_points(args.received, 13), args.tolerance_m)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    writer = csv.DictWriter(sys.stdout, result)
    writer.writeheader()
    writer.writerow(result)


if __name__ == '__main__':
    main()
