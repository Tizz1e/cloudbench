"""Replay tagged Livox map updates with bounded error and distinct output positions."""
import argparse
import csv
import json
import math
import struct
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

from combinations import integer, spread, varint


BIAS = 1 << 20
POINT = struct.Struct('<fff5xBx')  # Packed Livox XYZ and tag in a 19-byte record
HEADER = struct.Struct('<4sBI')


def compact_axis(key):
    x = key & 0x1249249249249249
    x = (x ^ (x >> 2)) & 0x10c30c30c30c30c3
    x = (x ^ (x >> 4)) & 0x100f00f00f00f00f
    x = (x ^ (x >> 8)) & 0x1f0000ff0000ff
    x = (x ^ (x >> 16)) & 0x1f00000000ffff
    return (x ^ (x >> 32)) & 0x1fffff


def center(address):
    """Return coordinates in half-millimetres, including integer-mm exact leaves."""
    level, key = address
    width = 1 << level
    return tuple(2 * (compact_axis(key >> j) * width - BIAS) + width - 1
                 for j in range(3))


class MapEncoder:
    def __init__(self, max_level, cap_mm):
        self.max_level = max_level
        self.cap2 = (2 * cap_mm) ** 2
        self.addresses = {}
        self.tags = {}

    def assign(self, point):
        x, y, z = point
        key = spread(x + BIAS) | (spread(y + BIAS) << 1) | (spread(z + BIAS) << 2)
        for level in range(self.max_level, -1, -1):
            address = (level, key >> (3 * level))
            if address in self.tags:
                continue
            width = 1 << level
            # Centre of [lo, lo + width - 1] on the source's integer-mm lattice.
            errors = tuple(abs(width - 1 - 2 * (v % width)) for v in point)
            if any(e and 5 * e >= 2 * abs(v) for e, v in zip(errors, point)):
                continue
            if sum(e * e for e in errors) <= self.cap2:
                return address
        raise RuntimeError('exact leaf unavailable')

    def encode(self, rows, reset):
        if reset:
            self.addresses.clear()
            self.tags.clear()
        events = defaultdict(list)
        for point, tag in rows:
            address = self.addresses.get(point)
            if address is None:
                address = self.assign(point)
                self.addresses[point] = address
            if self.tags.get(address) != tag:
                level, key = address
                events[level].append((key, tag))
                self.tags[address] = tag
        body = bytearray(varint(len(events)))
        for level, updates in sorted(events.items()):
            # Stable sort keeps all tag transitions at a position in acquisition order.
            updates.sort(key=lambda pair: pair[0])
            body.append(level)
            body.extend(varint(len(updates)))
            previous = 0
            for key, _ in updates:
                body.extend(varint(key - previous))
                previous = key
            body.extend(tag for _, tag in updates)
        payload = zlib.compress(body, 6)
        return HEADER.pack(b'TCM1', reset, len(payload)) + payload


def apply(frame, receiver):
    magic, reset, size = HEADER.unpack_from(frame)
    if magic != b'TCM1' or size != len(frame) - HEADER.size:
        raise ValueError('bad tagged-map frame')
    if reset:
        receiver.clear()
    stream = iter(zlib.decompress(frame[HEADER.size:]))
    for _ in range(integer(stream)):
        level, count = next(stream), integer(stream)
        keys = []
        key = 0
        for _ in range(count):
            key += integer(stream)
            keys.append(key)
        for key in keys:
            receiver[level, key] = next(stream)
    if next(stream, None) is not None:
        raise ValueError('unexpected tagged-map data')


def windows(path):
    meta = json.loads(Path(str(path) + '.json').read_text())
    with path.open('rb') as src:
        for sample in meta['samples']:
            frames = []
            for info in sample['frames']:
                count = info['count']
                data = src.read(count * POINT.size)
                if len(data) != count * POINT.size:
                    raise ValueError('short input')
                rows = []
                for x, y, z, tag in POINT.iter_unpack(data):
                    xyz = (x, y, z)
                    mm = tuple(round(v * 1000) for v in xyz)
                    if struct.pack('<3f', *(v / 1000 for v in mm)) != struct.pack('<3f', *xyz):
                        raise ValueError('requires bit-exact integer-mm Livox geometry')
                    rows.append((mm, tag))
                frames.append(rows)
            yield frames
        if src.read(1):
            raise ValueError('metadata count mismatch')


def measure(path, max_level, cap_mm):
    count = unique = bits = 0
    squared_sum = max_squared = max_relative = 0
    times = []
    receiver = {}
    for frames in windows(path):
        sender = MapEncoder(max_level, cap_mm)
        reference = {}
        for index, rows in enumerate(frames):
            start = time.perf_counter()
            frame = sender.encode(rows, reset=(index == 0))
            times.append(1000 * (time.perf_counter() - start))
            apply(frame, receiver)
            reference.update(rows)
            if len(reference) != len(receiver) or any(
                    receiver[sender.addresses[p]] != tag for p, tag in reference.items()):
                raise ValueError('decoded map differs from tagged reference')
            count += len(rows)
            bits += 8 * (len(frame) + 40 * math.ceil(len(frame) / 1460))
        outputs = set()
        for p in reference:
            q = center(sender.addresses[p])
            outputs.add(q)
            errors = [abs(c / 2 - v) for c, v in zip(q, p)]
            squared = sum(e * e for e in errors)
            if squared > cap_mm ** 2 or any(e > 0.2 * abs(v) for e, v in zip(errors, p)):
                raise ValueError('decoded position exceeds error budget')
            squared_sum += squared
            max_squared = max(max_squared, squared)
            relative = max((e / abs(v) for e, v in zip(errors, p) if v), default=0.)
            max_relative = max(max_relative, relative)
        if len(outputs) != len(reference):
            raise ValueError('distinct source positions merged')
        unique += len(reference)
    return dict(dataset=path.stem, max_level=max_level, abs_cap_mm=cap_mm,
                observations=count, distinct_xyz_across_windows=unique, net_bpp=bits / count,
                rmse_mm=math.sqrt(squared_sum / unique), max_mm=math.sqrt(max_squared),
                max_axis_relative=max_relative, encode_p95_ms=sorted(times)[math.ceil(.95 * len(times))-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--levels', type=int, nargs='+', default=[0, 8])
    parser.add_argument('--cap-mm', type=float, default=200)
    args = parser.parse_args()
    if not (math.isfinite(args.cap_mm) and args.cap_mm >= 0 and
            all(0 <= level <= 20 for level in args.levels)):
        parser.error('expected a finite nonnegative cap and grid levels 0 through 20')
    writer = None
    for path in args.inputs:
        for level in args.levels:
            row = measure(path, level, args.cap_mm)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, row)
                writer.writeheader()
            writer.writerow(row)
