import csv
import json
import math
import os
import random
import select
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


revisit, stream, replay, quality = sys.argv[1:]
point = struct.Struct('<fffB')
livox = struct.Struct('<fff5xBx')
count = struct.Struct('<I')


def points(*xs, tag=1):
    return [(x, 0, 0, tag) for x in xs]


def framed(scans, record=point):
    return b''.join(count.pack(len(scan)) + b''.join(record.pack(*p) for p in scan)
                    for scan in scans)


def decode(wire):
    raw = subprocess.check_output([stream, 'decode', 'map'], input=wire)
    rows = list(point.iter_unpack(raw))
    assert len(set(rows)) == len(rows), rows
    return set(rows)


def run(scans, expected, radius=3, record=point, grid=0, group=1, align=False, align_range=None,
        align_yaw=False):
    command = [revisit, str(record.size), str(radius), str(grid), str(group)]
    if align or align_yaw:
        command.append('--align-yaw' if align_yaw else '--align')
    if align_range is not None:
        command.append(f'--align-range-mm={align_range}')
    wire = subprocess.check_output(command, input=framed(scans, record))
    expected = {point.unpack(point.pack(*p)) for p in expected}
    assert decode(wire) == expected


def exhaustive(scans, radius):
    installed = set()
    for scan in scans:
        observations = {point.unpack(point.pack(*p)) for p in scan}
        candidates = {
            p: {q for q in installed if p[3] == q[3] and math.dist(p[:3], q[:3]) <= radius}
            for p in observations - installed
        }
        for p, choices in candidates.items():
            if len(choices) != 1:
                installed.add(p)
                continue
            q = next(iter(choices))
            if q in observations or sum(q in others for others in candidates.values()) > 1:
                installed.add(p)
    return installed


# A nearby repeat is omitted. A different tag and a point outside the sphere
# are retained even when they share spatial buckets with older observations.
run([points(-0.001), [], points(0.001) + points(0.001, tag=2) +
     [(0.001, 0.002, 0.002, 1)]],
    points(-0.001) + points(0.001, tag=2) + [(0.001, 0.002, 0.002, 1)])
run([points(0.0), points(0.002), points(0.004)], points(0.0, 0.004), record=livox)
run([points(0.0), points(0.002)], points(0.0), grid=5)

# An exact co-observation reserves the earlier point. Two observations
# competing for that same point or one with two candidates remain distinct.
run([points(0.0), points(0.0, 0.002)], points(0.0, 0.002))
run([points(0.0), points(-0.002, 0.002)], points(-0.002, 0.0, 0.002))
run([points(0.0, 0.004), points(0.002, -0.001)],
    points(-0.001, 0.0, 0.002, 0.004))
run([points(-0.0, 0.0), points(0.0, 0.002)], points(0.0, 0.002))
run([points(1e20), points(1e20)], points(1e20))
run([points(0.0), points(0.002)], points(0.0, 0.002), radius=0)
run([points(0.0), points(-0.0, 0.0), points(0.002, 0.0, 0.002, -0.0) + points(0.0, tag=2)],
    points(0.0, 0.002) + points(0.0, tag=2), group=3, align=True)

# These points have the same compact signature, shard and first probe slot.
# A fingerprint collision must never identify the distant cell as this cell.
schema = [(79354, 36955, 18642), (99916, -83494, -4846)]
collision = [(*((value + 0.5) * 0.002 for value in xyz), 1) for xyz in schema]
x, y, z, tag = collision[0]
run([collision, [(x + 0.0004, y, z, tag)]], collision, radius=1)

# Once a cell is crowded the search conservatively keeps nearby observations.
# Exact duplicates that were outside the spatial index still deduplicate.
crowded = points(*(i * 0.00001 for i in range(48))) + [(0.005, 0.005, 0.005, 1)]
near_corner = [(0.0052, 0.005, 0.005, 1)]
run([crowded, [crowded[-1]], near_corner, [crowded[-1]]], crowded + near_corner,
    group=2)

rng = random.Random(681)
scans = []
for _ in range(10):
    scans.append([(*(rng.randint(-8, 8) / 1000 for _ in range(3)), rng.randrange(3))
                  for _ in range(45)])
for radius in (1, 3, 5):
    run(scans, exhaustive(scans, radius / 1000), radius=radius)
    run(scans, exhaustive(scans, radius / 1000), radius=radius, group=4)

# A coherent translation resolves a nearby ambiguous pair without changing the
# reference coordinates. Opposing translations leave the ambiguity intact.
anchors = points(*(i * 0.05 for i in range(1, 81)))
pair = points(-0.2, -0.196)
prior = anchors + pair
ambiguous = points(-0.1981)
aligned = [(x + 0.0019, y, z, tag) for x, y, z, tag in anchors] + ambiguous
run([prior, aligned], prior + ambiguous)
run([prior, aligned], prior, align=True)
opposed = [(x + (-1)**i * 0.0019, y, z, tag)
           for i, (x, y, z, tag) in enumerate(anchors)] + ambiguous
run([prior, opposed], prior + ambiguous, align=True, group=2)
unseen = points(-0.3)
novel = points(-0.2978)
run([anchors + unseen, anchors + novel], anchors + unseen)
run([anchors + unseen, anchors + novel], anchors + unseen + novel, align=True)

large_shift = [(x + 0.006, y, z, tag) for x, y, z, tag in anchors[:-1]]
outside = [(anchors[-1][0] + 0.012, 0, 0, 1)]
run([anchors, large_shift + outside], anchors + large_shift + outside, align=True)
run([anchors, large_shift + outside], anchors + outside, align_range=8, group=2)
split_shift = [(x + (-1)**i * 0.006, y, z, tag)
               for i, (x, y, z, tag) in enumerate(anchors)]
run([anchors, split_shift], anchors + split_shift, align_range=8)
assert subprocess.run([revisit, '13', '3', '0', '--align-range-mm=2'],
                      capture_output=True).returncode

# Both candidates fit the wide search, but only one fits the narrower retry.
distractors = [(x - 0.007, y, z, tag) for x, y, z, tag in anchors]
run([anchors + distractors, large_shift], anchors + distractors, align_range=16)
wide_shift = [(x + 0.0135, y, z, tag) for x, y, z, tag in anchors]
run([anchors, wide_shift], anchors, align_range=16)

# A small rotation over a wide, registered scan cannot be fitted by a common
# translation. A new point and two co-visible competitors still survive.
yaw_anchors = [((i % 40 - 19.5) * .11, (i // 40 - 5.5) * .19, i % 5 * .035, i % 3)
               for i in range(480)]
angle = 0.0045
rotated = [(math.cos(angle) * x - math.sin(angle) * y + .001,
            math.sin(angle) * x + math.cos(angle) * y - .001, z, tag)
           for x, y, z, tag in yaw_anchors]
far_novel = (9.0, 0.0, 0.0, 2)
run([yaw_anchors, [*rotated, far_novel]], [*yaw_anchors, far_novel],
    align_range=16, align_yaw=True, group=2)
x, y, z, tag = rotated[0]
competitor = (x + .0002, y, z, tag)
run([yaw_anchors, [*rotated, far_novel, competitor]],
    [*yaw_anchors, far_novel, rotated[0], competitor], align_range=16, align_yaw=True)
run([anchors, wide_shift], anchors, align_range=16, align_yaw=True)
assert subprocess.run([revisit, '13', '0', '0', '--align-yaw'], capture_output=True).returncode

# The upper cell is crowded but lies outside the corrected residual
# neighborhood of the point in the lower cell.
dense_neighbor = points(*(0.028 + i * 0.00001 for i in range(40)))
lower = points(0.014)
prior = anchors + dense_neighbor + lower
shifted_anchors = [(x + 0.005, y, z, tag) for x, y, z, tag in anchors]
run([prior, shifted_anchors + points(0.019)], prior, align_range=8)

if os.name == 'posix':
    # A slow partial scan must not hold an earlier complete scan in memory
    # beyond the flush deadline. After the rest arrives both frames decode.
    next_scan = framed([points(1.0)])
    with subprocess.Popen([revisit, '13', '3', '0', '8', '25'],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            child.stdin.write(framed([points(0.0)]) + next_scan[:6])
            child.stdin.flush()
            assert select.select([child.stdout], [], [], 5)[0]
            prefix = child.stdout.read(24)
            body = child.stdout.read(int.from_bytes(prefix[20:24], 'little'))
            assert decode(prefix + body) == set(points(0.0))
            child.stdin.write(next_scan[6:])
            child.stdin.close()
            assert decode(child.stdout.read()) == set(points(1.0))
            assert not child.wait(timeout=5)
        finally:
            if child.poll() is None:
                child.kill()

for malformed in (b'\x01', count.pack(1), count.pack(2**32 - 1),
                  framed([points(float('inf'))])):
    result = subprocess.run([revisit, '13', '3', '0'], input=malformed,
                            capture_output=True)
    assert result.returncode and not result.stdout

with tempfile.TemporaryDirectory() as work:
    directory = Path(work)
    (directory / 'capture').write_bytes(b''.join(
        point.pack(*p) for p in points(0.0, 0.002, 1.0)))
    (directory / 'reference').write_bytes(b''.join(point.pack(*p) for p in points(0.0, 1.0)))
    metadata = directory / 'metadata'
    metadata.write_text(json.dumps({'frames': [
        {'count': n, 'timebase': 1_000_000_000 + i * 50_000_000}
        for i, n in enumerate((1, 0, 2))]}))
    command = [sys.executable, replay, revisit, stream, directory / 'capture',
               metadata, '--stride', '13', '--repeats', '1',
               '--fused-reference', directory / 'reference', '--tolerance-m', '0.003']
    raw = subprocess.check_output([*command, '--radius-mm', '0', '3'], text=True)
    exact, fuzzy = list(csv.DictReader(raw.splitlines()))
    assert (exact['scans'], exact['map_points'], exact['extra']) == ('3', '3', '1')
    assert (fuzzy['map_points'], fuzzy['missing'], fuzzy['extra']) == ('2', '0', '0')
    sweep = subprocess.check_output(
        [*command, '--radius-mm', '3', '--grid-mm', '5', '7', '--scans-per-frame', '1', '3'],
        text=True)
    rows = list(csv.DictReader(sweep.splitlines()))
    assert [(row['grid_mm'], row['scans_per_frame'], row['wire_frames']) for row in rows] == [
        ('5', '1', '2'), ('5', '3', '1'), ('7', '1', '2'), ('7', '3', '1')]
    assert all(row['map_points'] == '2' and row['collision_fraction'] == '0.0' for row in rows)
    gated = subprocess.run(
        [*command, '--radius-mm', '0', '3', '--max-collision-fraction', '0.1',
         '--input-rate', '100', '--max-network-mbps', '0.000001'],
        capture_output=True, text=True)
    assert gated.returncode == 1
    assert 'radius 0 mm: collision fraction 0.5' in gated.stderr
    assert 'radius 3 mm: modeled bitrate' in gated.stderr
    assert len(list(csv.DictReader(gated.stdout.splitlines()))) == 2
    passed = subprocess.check_output(
        [*command, '--radius-mm', '3', '--max-collision-fraction', '0',
         '--cloudquality', quality, '--input-rate', '100', '--max-network-mbps', '1'],
        text=True)
    accepted = next(csv.DictReader(passed.splitlines()))
    assert accepted['collision_fraction'] == '0.0' and float(accepted['modeled_network_mbps']) < 1
    timeline = [*command, '--radius-mm', '0', '3', '--scans-per-frame', '1', '2',
                '--timestamp-field', 'timebase', '--max-p95-ms', '20',
                '--max-collision-fraction', '0.1', '--recommend', '--align-yaw']
    pick = subprocess.run(timeline, capture_output=True, text=True, check=True)
    rows = {(row['radius_mm'], row['scans_per_frame']): row
            for row in csv.DictReader(pick.stdout.splitlines())}
    assert rows['3', '1']['within_limits'] == '1'
    assert rows['3', '2']['within_limits'] == '0'
    assert rows['0', '1']['align_yaw'] == '0' and rows['3', '1']['align_yaw'] == '1'
    assert 50 <= float(rows['3', '2']['modeled_p95_ms']) < 60
    assert rows['3', '1']['input_duration_s'] == '0.1'
    selected = json.loads(pick.stderr.split('recommended profile ', 1)[1])
    assert (selected['radius_mm'], selected['scans_per_frame'], selected['align_yaw']) == (3, 1, True)
    rejected = subprocess.run([*timeline, '--channel-mbps', '0.00001'],
                              capture_output=True, text=True)
    assert rejected.returncode == 1 and 'modeled bitrate' in rejected.stderr
    overloaded = subprocess.run(
        [*command, '--radius-mm', '3', '--input-rate', '1000000000', '--channel-mbps', '1e9',
         '--require-codec-fit', '--recommend'], capture_output=True, text=True)
    assert overloaded.returncode == 1 and 'encoder elapsed' in overloaded.stderr
    row = next(csv.DictReader(overloaded.stdout.splitlines()))
    assert row['within_limits'] == '0' and float(row['encode_elapsed_over_input']) > 1
    if sys.platform.startswith('linux') or sys.platform == 'darwin':
        memory_gate = subprocess.run(
            [*command, '--radius-mm', '3', '--max-rss-mib', '0.01'],
            capture_output=True, text=True)
        assert memory_gate.returncode == 1 and 'encoder RSS' in memory_gate.stderr
    converter = Path(replay).with_name('revisit_input.py')
    frame_command = [sys.executable, converter, directory / 'capture', metadata, '--stride', '13']
    assert subprocess.check_output(frame_command) == framed([points(0.0), [], points(0.002, 1.0)])
    metadata.write_text('[2]')
    assert subprocess.run(command, capture_output=True).returncode
    invalid = subprocess.run(frame_command, capture_output=True)
    assert invalid.returncode and not invalid.stdout

    reference = directory / 'reference'
    received = directory / 'received'
    python_quality = Path(replay).with_name('map_quality.py')

    # The first reference can match both targets. The later one can match
    # only the first target, so the evaluator must reassign the first pair.
    cases = [(points(0.0, -0.003), points(-0.001, 0.002) + points(0.0, tag=2), 0.003)]
    # A saturated neighborhood stays unmatchable while later references can
    # still match points outside its exhausted candidates.
    cases.append((points(0, 0.01, 0.02, 0.03, 0.04, 0.05),
                  points(0.005, 0.015, 0.048, 0.065), 0.02))
    cases += [(scans[i], scans[i + 1], 0.005) for i in range(len(scans) - 1)]
    cases += [(points(0, 0, tag=3), points(0, 0, 0, tag=3), 0),
              ([], points(0, 0), 0.01)]
    for left, right, tolerance in cases:
        left, right = sorted(left), sorted(right)
        # Reverse only the native input once to exercise order independence.
        reference.write_bytes(b''.join(livox.pack(*p) for p in reversed(left)))
        received.write_bytes(b''.join(point.pack(*p) for p in reversed(right)))
        native = subprocess.check_output(
            [quality, 'tagged', reference, received, str(tolerance), '19'], text=True)
        reference.write_bytes(b''.join(livox.pack(*p) for p in left))
        received.write_bytes(b''.join(point.pack(*p) for p in right))
        python = subprocess.check_output(
            [sys.executable, python_quality, reference, received, '--reference-stride', '19',
             '--tolerance-m', str(tolerance)], text=True)
        candidate, expected = [next(csv.DictReader(result.splitlines())) for result in (native, python)]
        for field in expected:
            assert math.isclose(float(candidate[field]), float(expected[field]), abs_tol=1e-12)
        for field, data in [('reference_duplicates', left), ('received_duplicates', right)]:
            assert int(candidate[field]) == len(data) - len(set(data))
    assert subprocess.run([quality, 'tagged', reference, received, 'nan'],
                          capture_output=True).returncode

    # Both files cross a 64 KiB read boundary, at different records.
    large = [(i * .02, -.5, .25, i % 8) for i in range(5100)]
    reference.write_bytes(b''.join(livox.pack(*p) for p in large))
    received.write_bytes(b''.join(point.pack(*p) for p in reversed(large)))
    exact = [quality, 'tagged', reference, received, '0', '19']
    result = next(csv.DictReader(subprocess.check_output(exact, text=True).splitlines()))
    assert result['matched'] == '5100' and result['missing'] == result['extra'] == '0'
    with received.open('ab') as target:
        target.write(b'\x00')
    invalid = subprocess.run(exact, capture_output=True)
    assert invalid.returncode and b'invalid tagged map record layout' in invalid.stderr
