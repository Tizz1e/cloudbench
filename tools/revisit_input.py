"""Prefix packed registered scans with their little-endian record counts."""

import argparse
import json
import struct
import sys
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path


COUNT = struct.Struct('<I')


def scan_counts(path):
    return counts_from_metadata(json.loads(path.read_text()), path)


def counts_from_metadata(metadata, path):
    if isinstance(metadata, dict):
        frames = metadata.get('frames')
        if not isinstance(frames, list) or not all(isinstance(frame, dict) for frame in frames):
            raise ValueError(f'{path}: expected a frames array')
        metadata = [frame.get('count') for frame in frames]
    if not isinstance(metadata, list) or not metadata:
        raise ValueError(f'{path}: expected scan counts')
    if any(type(count) is not int or count < 0 for count in metadata):
        raise ValueError(f'{path}: scan counts must be nonnegative integers')
    return metadata


def validate_capture_size(size, counts, stride):
    if any(count * stride > 64 * 1024**2 for count in counts):
        raise ValueError('a source scan exceeds 64 MiB')
    if not size or sum(counts) * stride != size:
        raise ValueError('scan counts do not match the nonempty input capture')


def capture_timing(counts, rate, timestamp_field, metadata):
    ends = list(accumulate(counts))
    if rate is not None:
        return ends, [end / rate for end in ends], lambda first: first / rate

    if not isinstance(metadata, dict):
        raise ValueError('recorded timing requires a frames array with nanosecond timestamps')
    timestamps = [frame.get(timestamp_field) for frame in metadata['frames']]
    if (any(type(stamp) is not int or not 0 <= stamp < 2**64 for stamp in timestamps) or
            any(left > right for left, right in zip(timestamps, timestamps[1:])) or
            timestamps[0] == timestamps[-1]):
        raise ValueError(f'{timestamp_field} must contain ordered nanosecond timestamps '
                         'with a positive duration')
    offset = timestamps[0]
    ready = [(stamp - offset) / 1e9 for stamp in timestamps]
    return ends, ready, lambda first: ready[bisect_right(ends, first)]


def read_frame_event(stream, previous_end, observations, with_scan=False):
    event = stream.readline().split()
    if len(event) != (4 if with_scan else 3) or event[0] != b'frame':
        raise ValueError(f'expected encoder frame event, received {b" ".join(event)!r}')
    first, end, *scan = map(int, event[1:])
    if not previous_end <= first < end <= observations:
        raise ValueError(f'invalid encoder observation range {first}..{end}')
    return first, end, scan[0] if with_scan else None


def write_scans(capture, counts, stride, output):
    with capture.open('rb') as source:
        validate_capture_size(source.seek(0, 2), counts, stride)
        source.seek(0)
        for count in counts:
            output.write(COUNT.pack(count))
            remaining = count * stride
            while remaining:
                data = source.read(min(remaining, 1024**2))
                if not data:
                    raise ValueError('capture ended inside a scan')
                output.write(data)
                remaining -= len(data)
        if source.read(1):
            raise ValueError('extra records after the last scan')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('scan_metadata', type=Path, help='JSON counts or frames with count fields')
    parser.add_argument('--stride', type=int, choices=(13, 19), default=19)
    args = parser.parse_args()
    try:
        write_scans(args.capture, scan_counts(args.scan_metadata), args.stride, sys.stdout.buffer)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
