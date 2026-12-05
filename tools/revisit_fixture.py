"""Generate registered scans with known new geometry, drift and local jitter."""

import argparse
import json
import math
import random
from pathlib import Path

from map_quality import LIVOX_TAG, XYZ_TAG


SCAN_SIZE = 2048
INITIAL_POINTS = 4 * SCAN_SIZE


def load_seeds(source, stride):
    record = {13: XYZ_TAG, 19: LIVOX_TAG}[stride]
    points = {}
    with source.open('rb') as raw:
        while data := raw.read(stride * 8192):
            for x, y, z, tag in record.iter_unpack(data):
                if all(map(math.isfinite, (x, y, z))):
                    key = (round(x * 100), round(y * 100), round(z * 100), tag)
                    points.setdefault(key, (x, y, z, tag))
                    if len(points) == 45_000:
                        return list(points.values())
    if len(points) <= INITIAL_POINTS:
        raise ValueError(f'need more than {INITIAL_POINTS} unique seed cells')
    return list(points.values())


def rotate_repeats(points, angle):
    if not points or not angle:
        yield from points
        return
    origin_x = math.fsum(point[0] for point in points) / len(points)
    origin_y = math.fsum(point[1] for point in points) / len(points)
    sine, cosine = math.sin(angle), math.cos(angle)
    for x, y, z, tag in points:
        dx, dy = x - origin_x, y - origin_y
        yield origin_x + cosine * dx - sine * dy, origin_y + sine * dx + cosine * dy, z, tag


def generate(args):
    seeds = load_seeds(args.source, args.source_stride)
    rng = random.Random(args.seed)
    rng.shuffle(seeds)
    truth = seeds[:INITIAL_POINTS]
    counts = [SCAN_SIZE] * (4 + args.scans)
    jitter = args.jitter_mm / 1000
    drift = args.drift_mm / 1000
    yaw = math.radians(args.yaw_deg)
    # Move each new copy into a separate region of the synthetic map.
    xs = [p[0] for p in seeds]
    region_size = max(120, math.ceil(max(xs) - min(xs)) + 1)
    with args.output.with_suffix('.xyz13').open('wb') as out:
        out.write(b''.join(XYZ_TAG.pack(*point) for point in truth))
        for scan in range(args.scans):
            observed = rng.sample(truth[-INITIAL_POINTS:], SCAN_SIZE - args.novel)
            dx, dy, dz = (rng.uniform(-drift, drift) for _ in range(3))
            if yaw:
                observed = rotate_repeats(observed, rng.uniform(-yaw, yaw))
            out.write(b''.join(
                XYZ_TAG.pack(x + dx + rng.uniform(-jitter, jitter),
                             y + dy + rng.uniform(-jitter, jitter),
                             z + dz + rng.uniform(-jitter, jitter), tag)
                for x, y, z, tag in observed))
            for index in range(scan * args.novel, (scan + 1) * args.novel):
                region, offset = divmod(index, len(seeds) - INITIAL_POINTS)
                x, y, z, tag = seeds[INITIAL_POINTS + offset]
                point = (x + region_size * (region + 1), y, z, tag)
                out.write(XYZ_TAG.pack(*point))
                truth.append(point)
    args.output.with_suffix('.json').write_text(json.dumps(counts) + '\n')
    args.output.with_suffix('.ref').write_bytes(b''.join(XYZ_TAG.pack(*point) for point in truth))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path, help='prefix for .xyz13, .json and .ref')
    parser.add_argument('--source-stride', type=int, choices=(13, 19), default=19)
    parser.add_argument('--scans', type=int, default=2048, help='scans after the initial four')
    parser.add_argument('--novel', type=int, default=64, help='new points per scan')
    parser.add_argument('--drift-mm', type=float, default=1.2, help='maximum scan shift per axis')
    parser.add_argument('--jitter-mm', type=float, default=0.35, help='maximum local noise per axis')
    parser.add_argument('--yaw-deg', type=float, default=0,
                        help='maximum random rotation of repeated points around Z in each scan')
    parser.add_argument('--seed', type=int, default=938421)
    args = parser.parse_args()
    if args.scans <= 0 or not 1 <= args.novel <= SCAN_SIZE:
        parser.error('scans must be positive and novel between 1 and 2048')
    if not all(math.isfinite(x) and x >= 0 for x in (args.drift_mm, args.jitter_mm, args.yaw_deg)):
        parser.error('drift, jitter and yaw must be finite and nonnegative')
    try:
        generate(args)
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
