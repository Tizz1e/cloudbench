"""Exercise the tagged map sender, byte-stream receiver, and offline scorer."""

import csv
import io
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


STREAM, QUALITY, REPLAY = sys.argv[1:]
XYZ_TAG = struct.Struct('<fffB')
LIVOX = struct.Struct('<fffIBBB')


def tagged(points):
    return b''.join(XYZ_TAG.pack(*point) for point in points)


def score(reference, received, *options):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        original, decoded = root / 'reference.bin', root / 'decoded.bin'
        original.write_bytes(reference)
        decoded.write_bytes(received)
        output = subprocess.check_output(
            [sys.executable, QUALITY, original, decoded, *options], text=True)
        return next(csv.DictReader(io.StringIO(output)))


def check_stream():
    first = (1.010, 2.0, 3.0, 7)
    second = (1.020, 2.0, 3.0, 7)  # Same 5 cm cell, different point.
    retagged = (*first[:3], 8)
    arbitrary = (-1.234567, 10.1, 0.1, 0)
    origin = (0.0, 0.0, 0.0, 9)
    signed_zero = (-0.0, 0.0, -0.0, 9)
    scans = [first, second, origin, first, arbitrary, retagged, first, signed_zero,
             second, arbitrary, retagged, signed_zero]
    expected = tagged([first, second, origin, arbitrary, retagged])

    for stride in (13, 19):
        data = (tagged(scans) if stride == 13 else
                b''.join(LIVOX.pack(*point[:3], i * 100, i, point[3], 2)
                         for i, point in enumerate(scans)))
        command = [STREAM, 'encode', 'map', str(stride), '4']
        encoded = subprocess.check_output(command, input=data)
        assert encoded == subprocess.check_output(command, input=data[:8 * stride])

        decode = [STREAM, 'decode', 'map']
        with subprocess.Popen(decode, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              bufsize=0) as receiver:
            for offset in range(0, len(encoded), 7):
                receiver.stdin.write(encoded[offset:offset + 7])
            restored, _ = receiver.communicate(timeout=10)
            assert receiver.returncode == 0
        assert restored == expected
        wrong_size = subprocess.check_output(
            [STREAM, 'encode', 'millimeter', '19'],
            input=LIVOX.pack(1.0, 2.0, 3.0, 0, 0, 7, 0))
        for bad in (encoded[:-1], wrong_size):
            assert subprocess.run(decode, input=bad, capture_output=True).returncode

    quality = score(tagged([retagged, second, arbitrary, first, origin]), restored)
    assert quality['matched'] == '5'
    assert quality['missing'] == quality['extra'] == quality['shifted'] == '0'

    damaged = tagged([first, first, origin, arbitrary, retagged])
    quality = score(expected, damaged)
    assert quality['missing'] == quality['extra'] == '1'


def check_tolerance():
    # A greedy matcher would consume the only candidate for the second point.
    reference = LIVOX.pack(0, 0, 0, 0, 0, 7, 0) + LIVOX.pack(0.1, 0, 0, 0, 0, 7, 0)
    received = tagged([(0, 0, 0, 7), (-0.1, 0, 0, 7), (0.1, 0, 0, 8), (1, 0, 0, 7)])
    quality = score(reference, received, '--reference-stride', '19', '--tolerance-m', '0.11')
    assert quality['matched'] == quality['shifted'] == quality['extra'] == '2'
    assert quality['missing'] == '0'
    assert math.isclose(float(quality['max_shift_m']), 0.1, rel_tol=1e-6)
    assert math.isclose(float(quality['matched_rmse_m']), 0.1, rel_tol=1e-6)


def check_morton():
    rng = random.Random(42)
    largest = ((2**21 - 1) / 1000,) * 3 + (17,)
    points = [(0.0, 0.0, 0.0, 0), largest, (*largest[:3], 18)]
    points += [tuple(rng.randrange(2**21) / 1000 for _ in range(3))
               + (rng.randrange(256),) for _ in range(1000)]
    data = tagged(points)
    command = [STREAM, 'encode', 'map-morton', '13', str(len(points))]
    encoded = subprocess.check_output(command, input=data + data)
    assert encoded[4] == 5
    assert encoded == subprocess.check_output(command, input=data)
    restored = subprocess.check_output([STREAM, 'decode', 'map'], input=encoded)
    assert len(restored) == len(data)
    assert set(XYZ_TAG.iter_unpack(restored)) == set(XYZ_TAG.iter_unpack(data))

    # Off-grid floats and axis spans larger than 21 bits use the old frame.
    for extra in [(-0.3, 0.123456, 0.0, 7), (2**21 / 1000, 0.0, 0.0, 9)]:
        fallback = data + tagged([extra])
        command[-1] = str(len(points) + 1)
        packed = subprocess.check_output(command, input=fallback)
        assert packed[4] == 4
        assert subprocess.check_output([STREAM, 'decode', 'map'], input=packed) == fallback
        # A receiver accepts consecutive frames from both encodings.
        mixed = subprocess.check_output([STREAM, 'decode', 'map'], input=encoded + packed)
        assert mixed == restored + fallback

    assert subprocess.run([STREAM, 'decode', 'map'], input=encoded[:-1],
                          capture_output=True).returncode

    signed_zero = tagged([(-0.0, 0.0, 0.0, 10)])
    positive_zero = tagged([(0.0, 0.0, 0.0, 10)])
    packed = subprocess.check_output(
        [STREAM, 'encode', 'map-morton', '13', '1'], input=signed_zero + positive_zero)
    assert packed[4] == 4
    assert subprocess.check_output([STREAM, 'decode', 'map'], input=packed) == signed_zero


def check_grid():
    first = (0.001, 0.001, 0.001, 7)
    neighbor = (0.002, 0.002, 0.002, 7)
    center = (0, 0, 0, 7)
    tagged_center = (0, 0, 0, 8)
    exact_first = (0.010, 0, 0, 7)
    exact_neighbor = (0.011, 0, 0, 7)
    negative = (-0.0092, -0.0093, -0.0094, 17)
    negative_center = (-0.010, -0.010, -0.010, 17)
    off_grid_range = (1e20, 2e20, -3e20, 9)
    points = [first, neighbor, center, center, (*first[:3], 8), exact_first,
              exact_neighbor, negative, off_grid_range, first, neighbor, center]
    expected = [first, neighbor, center, tagged_center, exact_first, exact_neighbor,
                negative_center, off_grid_range]
    decode = [STREAM, 'decode', 'map']
    # Resolve a center within the same batch and in a later batch.
    for batch in (1, 2, 4, len(points)):
        encode = [STREAM, 'encode', 'map-grid', '13', str(batch), '10']
        stream = subprocess.check_output(encode, input=tagged(points))
        assert stream[4] == 7
        restored = subprocess.check_output(decode, input=stream)
        assert len(restored) == len(expected) * XYZ_TAG.size
        assert set(XYZ_TAG.iter_unpack(restored)) == set(XYZ_TAG.iter_unpack(tagged(expected)))
        assert subprocess.run(decode, input=stream[:-1], capture_output=True).returncode

    wide = tagged([(-2000, 0, 0, 1), (2000, 0, 0, 2)])
    stream = subprocess.check_output([STREAM, 'encode', 'map-grid', '13', '2', '1'], input=wide)
    assert subprocess.check_output(decode, input=stream) == wide

    # Method 6 from an earlier sender contains a rounded and an exact subframe.
    legacy = bytes.fromhex(
        '434c4401060000000d0000000200000002000000600000000a0000002a000000'
        '434c4401050000000d00000001000000010000001200000028b52ffd200e4d000018000007010006c002'
        '434c4401020000000d00000001000000010000001600000028b52ffd200d6900006f12033b6f12033b6f12033b07')
    assert subprocess.check_output(decode, input=legacy) == tagged([center, neighbor])
    for offset, value in ((24, 0), (28, 2**32 - 1)):
        invalid = bytearray(legacy)
        struct.pack_into('<I', invalid, offset, value)
        assert subprocess.run(decode, input=invalid, capture_output=True).returncode
    invalid = bytearray(stream)
    invalid[24] ^= 0xff
    assert subprocess.run(decode, input=invalid, capture_output=True).returncode

    # Keep the separate compressed lanes for large updates in the same stream.
    dense = [(x / 200, 1, 0, 3) for x in range(2049)]
    mixed = subprocess.check_output(
        [STREAM, 'encode', 'map-grid', '13', '2049', '5'],
        input=tagged(dense + [center, neighbor]))
    assert mixed[4] == 6
    assert mixed[28 + struct.unpack_from('<I', mixed, 20)[0]] == 7
    restored = subprocess.check_output(decode, input=mixed)
    assert len(restored) == (len(dense) + 2) * XYZ_TAG.size
    assert set(XYZ_TAG.iter_unpack(restored)) == set(XYZ_TAG.iter_unpack(tagged(dense + [center, neighbor])))


def check_grid_representative_growth():
    centers = [(x / 200, y / 200, 1, (x + y) % 4)
               for x in range(-32, 32) for y in range(-32, 32)]
    originals = [(x + 0.0008, y - 0.0012, z, tag) for x, y, z, tag in centers]
    rng = random.Random(43)
    distinct = centers.copy()
    rng.shuffle(distinct)
    # First populate the table, then resolve centers in a different order.
    source = tagged(originals + distinct + centers + originals)
    frames = subprocess.check_output(
        [STREAM, 'encode', 'map-grid', '13', '97', '5'], input=source)
    restored = subprocess.check_output([STREAM, 'decode', 'map'], input=frames)
    assert len(restored) == 2 * len(centers) * XYZ_TAG.size
    assert set(XYZ_TAG.iter_unpack(restored)) == set(XYZ_TAG.iter_unpack(tagged(centers + originals)))


def check_fused_replay():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        capture, fused = root / 'registered.bin', root / 'fused.bin'
        capture.write_bytes(tagged([(0, 0, 0, 7), (1.02, 0, 0, 7),
                                   (8, 0, 0, 8), (0, 0, 0, 7)]))
        fused.write_bytes(b''.join(LIVOX.pack(x, 0, 0, 0, 0, tag, 0)
                                    for x, tag in [(0, 7), (1, 7), (3, 7)]))
        command = [sys.executable, '-B', REPLAY, STREAM, capture, '--stride', '13',
                   '--batch', '1', '--repeats', '1']
        plain = subprocess.check_output(command, text=True)
        assert 'fused_reference' not in next(csv.DictReader(io.StringIO(plain)))
        command += ['--fused-reference', fused, '--reference-stride', '19',
                    '--tolerance-m', '0.03']
        result = subprocess.run(command + ['--max-collision-fraction', '0.6'],
                                text=True, capture_output=True)
        assert result.returncode == 1 and 'exceeds' in result.stderr
        rows = list(csv.DictReader(io.StringIO(result.stdout)))
        assert len(rows) == 6
        assert {row['mode'] for row in rows} == {'map', 'map-morton'}
        for row in rows:
            assert row['map_points'] == row['fused_reference'] == row['fused_received'] == '3'
            assert row['fused_matched'] == '2'
            assert row['fused_missing'] == row['fused_extra'] == row['fused_shifted'] == '1'
            assert math.isclose(float(row['fused_collision_fraction']), 2/3)
            assert math.isclose(float(row['fused_max_shift_m']), 0.02, abs_tol=1e-6)
        subprocess.run(command + ['--max-collision-fraction', '0.7'], check=True,
                       stdout=subprocess.DEVNULL)
        measured = subprocess.check_output(command + ['--grid-mm', '13'], text=True)
        rows = list(csv.DictReader(io.StringIO(measured)))
        rounded = [row for row in rows if row['mode'] == 'map-grid']
        assert len(rows) == 9 and len(rounded) == 3
        for row in rounded:
            assert row['grid_mm'] == '13' and int(row['source_shifted']) > 0
            assert float(row['source_max_shift_m']) <= math.sqrt(3) * .013 / 2
            assert row['fused_missing'] == row['fused_extra'] == '1'
        if hasattr(os, 'wait4') and (sys.platform == 'darwin' or sys.platform.startswith('linux')):
            measured = subprocess.check_output(command + ['--measure-rss'], text=True)
            rows = list(csv.DictReader(io.StringIO(measured)))
            assert len(rows) == 6
            for row in rows:
                assert float(row['encode_peak_rss_mib']) > 0
                assert float(row['decode_peak_rss_mib']) > 0
                assert row['fused_missing'] == row['fused_extra'] == '1'


if __name__ == '__main__':
    check_stream()
    check_tolerance()
    check_morton()
    check_grid()
    check_grid_representative_growth()
    check_fused_replay()
