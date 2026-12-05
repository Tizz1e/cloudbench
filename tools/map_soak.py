"""Paced tagged-map TCP replay with a bounded line-rate emulator."""

import argparse
import csv
import json
import math
import queue
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from map_quality import LIVOX_TAG, XYZ_TAG, compare
from map_replay import (HEADER, PACKET_OVERHEAD, TCP_MSS, add_network_options,
                        tcp_wire_bytes, validate_network_options, wait_with_peak_rss)


CHANNEL_BPS = 2_000_000


class TcpPacer:
    def __init__(self, channel_bps=CHANNEL_BPS, mss=TCP_MSS, packet_overhead=PACKET_OVERHEAD):
        self.channel_bps = channel_bps
        self.mss = mss
        self.packet_overhead = packet_overhead
        self.burst_seconds = (mss + packet_overhead) * 8 / channel_bps
        self.departure = time.monotonic()

    def send(self, connection, frame, include_ack):
        network = tcp_wire_bytes(len(frame), self.mss, self.packet_overhead, include_ack)
        # Credit at most one segment after a scheduling delay or idle time.
        now = time.monotonic()
        self.departure = max(self.departure, now - self.burst_seconds)
        self.departure += 8 * network / self.channel_bps
        if self.departure > now:
            time.sleep(self.departure - now)
        connection.sendall(frame)
        return network


def read_map_frame(source):
    header = source.read(HEADER.size)
    if not header:
        return None
    if len(header) != HEADER.size:
        raise ValueError('short tagged map frame header')
    magic, _, _, _, _, stride, original, kept, size = HEADER.unpack(header)
    if (magic != b'CLD\x01' or stride != XYZ_TAG.size or original != kept or
            not 1 <= kept <= (64 << 20) // XYZ_TAG.size or not 1 <= size <= (128 << 20)):
        raise ValueError('invalid tagged map frame header')
    payload = source.read(size)
    if len(payload) != size:
        raise ValueError('short tagged map frame payload')
    return header + payload, kept


def load_tracks(source, stride, count, separation_mm=0):
    record = {13: XYZ_TAG, 19: LIVOX_TAG}[stride]
    # Preserve the input order when selecting the fixture's distinct points.
    distinct = {}
    cells = {}
    neighbors = tuple(product((-1, 0, 1), repeat=3))

    def accept(key):
        if not separation_mm:
            return key not in distinct
        x, y, z, tag = key
        i, j, k = (v // separation_mm for v in (x, y, z))
        for dx, dy, dz in neighbors:
            others = cells.get((i + dx, j + dy, k + dz, tag), ())
            if any(math.dist(key[:3], other) <= separation_mm for other in others):
                return False
        cells.setdefault((i, j, k, tag), []).append(key[:3])
        return True

    with source.open('rb') as raw:
        while len(distinct) < count and (data := raw.read(stride * 8192)):
            for point in record.iter_unpack(data):
                xyz = point[:3]
                if all(map(math.isfinite, xyz)):
                    key = tuple(round(c * 1000) for c in xyz) + (point[3],)
                    if accept(key):
                        distinct[key] = point
                    if len(distinct) == count:
                        break
    if len(distinct) != count:
        raise ValueError(f'expected at least {count} distinct tagged millimeter points')
    return list(distinct.values()), list(distinct)


def synthetic_tracks(count, separation_mm):
    side = math.isqrt(count - 1) + 1
    step = max(20, separation_mm + 8)
    points = []
    for i in range(count):
        y, x = divmod(i, side)
        # A stepped surface with small offsets and several tags. X/Y spacing
        # keeps distinct fixture points outside the repeat-matching range.
        points.append((x * step + (i * 13) % 7, y * step + (i * 11) % 7,
                       (x // 12 + y // 15) * 17 + (i * 5) % 7, (i // 31) % 4))
    packed = [(x / 1000, y / 1000, z / 1000, tag) for x, y, z, tag in points]
    return packed, points


def runner(seconds, mode, stream, observations, stride, batch, novel, fixed_rate,
           grid_mm, *, revisit=None, radius_mm=None, group=1, align=False, scorer=None,
           flush_ms=0, align_range_mm=None, shift_mm=1, peak_novel=None,
           cycle_seconds=15, peak_seconds=2, bcc=False, bcc_compact=False, mss=TCP_MSS,
           packet_overhead=PACKET_OVERHEAD,
           summary_only=False):
    bcc_compact = bcc_compact or mode == 'map-bcc-compact'
    bcc = bcc or bcc_compact or mode == 'map-bcc'
    peak_novel = novel if peak_novel is None else peak_novel
    maximum_novel = max(novel, peak_novel)
    chunk = math.ceil(8192 / maximum_novel) * maximum_novel
    match_range = align_range_mm or radius_mm
    separation = 2 * match_range + 2 if match_range else 0
    if observations is None:
        positions, millimeters = synthetic_tracks(batch + chunk, separation)
    else:
        positions, millimeters = load_tracks(observations, stride, batch + chunk, separation)
    seed = millimeters[batch:]
    x, y, z = zip(*(point[:3] for point in millimeters))
    min_x, max_x = min(x), max(x)
    min_y, max_y = min(y), max(y)
    min_z, max_z = min(z), max(z)
    step_x = max(128_000, max_x - min_x + 1000)
    step_y = max(128_000, max_y - min_y + 1000)
    step_z = max(128_000, max_z - min_z + 1000)
    regions_y = max(1, min(48, (8_191_999 - max_y) // step_y + 1))
    if any(max(abs(c) for c in point[:3]) >= 8_192_000 for point in millimeters):
        raise ValueError('seed points exceed the exact millimeter range of the generated track')
    repeat_positions = positions[:batch - min(novel, peak_novel)]
    repeated = [b''.join(XYZ_TAG.pack(*point) for point in repeat_positions)]
    if radius_mm and shift_mm:
        repeated = [b''.join(XYZ_TAG.pack(x + dx / 1000, y + dy / 1000,
                                         z + dz / 1000, tag)
                             for x, y, z, tag in repeat_positions)
                    for dx, dy, dz in product((-shift_mm, shift_mm), repeat=3)]
    first = b''.join(XYZ_TAG.pack(*point) for point in positions[:batch])
    input_scans = queue.Queue()
    expected = queue.Queue()
    start = time.monotonic()
    frame_timeout = max(12.0, group * batch / (fixed_rate or 60_000) + 5.0)
    stats = {'batches': 0, 'delivered_batches': 0, 'queued_frames': 0, 'received_frames': 0,
             'observed': 0,
             'map_points': 0, 'network_bytes': 0, 'last_ready_s': 0.0,
             'last_delivery_s': 0.0,
             'peak_sender_rss_kib': None, 'peak_receiver_rss_kib': None,
             'max_input_lateness_ms': 0.0, 'max_undelivered_batches': 0,
             'offline_verification_s': 0.0}
    ready_lags, full_lags = [], []
    lags_by_rate = {}

    def new_region_points(cursor, count):
        points = bytearray()
        while count:
            region, offset = divmod(cursor, chunk)
            layer, row = divmod(region // 16, regions_y)
            dx = step_x * (1 + region % 16)
            dy = step_y * row
            dz = step_z * layer
            if max(abs(min_x + dx), abs(max_x + dx), abs(min_y + dy), abs(max_y + dy),
                   abs(min_z + dz), abs(max_z + dz)) >= 8_192_000:
                raise ValueError('generated track exceeds its exact millimeter range')
            take = min(count, chunk - offset)
            points.extend(b''.join(
                XYZ_TAG.pack((x + dx) / 1000, (y + dy) / 1000, (z + dz) / 1000, tag)
                for x, y, z, tag in seed[offset:offset + take]))
            cursor += take
            count -= take
        return points

    def produce(encoder):
        arrival = 0.0
        index = 0
        novel_cursor = 0
        with encoder.stdin:
            while arrival < seconds:
                # The peak occupies the last part of each cycle.
                peak_phase = arrival % cycle_seconds >= cycle_seconds - peak_seconds
                rate = fixed_rate or (1_000_000 if peak_phase else 60_000)
                first_observation = start + arrival
                arrival += batch / rate
                if index == 0:
                    payload = new_points = first
                else:
                    added = peak_novel if rate == 1_000_000 else novel
                    new_points = new_region_points(novel_cursor, added)
                    novel_cursor += added
                    payload = repeated[index % len(repeated)][:XYZ_TAG.size * (batch - added)] + new_points
                deadline = start + arrival
                time.sleep(max(0.0, deadline - time.monotonic()))
                late = (time.monotonic() - deadline) * 1000
                stats['max_input_lateness_ms'] = max(stats['max_input_lateness_ms'], late)
                stats['batches'] += 1
                stats['observed'] += batch
                stats['last_ready_s'] = arrival
                backlog = stats['batches'] - stats['delivered_batches']
                stats['max_undelivered_batches'] = max(stats['max_undelivered_batches'], backlog)
                input_scans.put((first_observation, deadline, new_points, rate))
                if revisit:
                    encoder.stdin.write(batch.to_bytes(4, 'little'))
                encoder.stdin.write(payload)
                encoder.stdin.flush()
                index += 1
        input_scans.put(None)

    def expect_frame(records):
        scans = []
        size = 0
        while size < records * XYZ_TAG.size:
            scan = input_scans.get(timeout=frame_timeout)
            if scan is None:
                raise ValueError('frame contains more records than expected from input scans')
            scans.append(scan)
            size += len(scan[2])
        if not scans or size != records * XYZ_TAG.size:
            raise ValueError('frame does not contain whole expected scan updates')
        stats['queued_frames'] += 1
        expected.put((scans[-1][1], b''.join(scan[2] for scan in scans),
                      [(scan[0], scan[3]) for scan in scans]))

    def verify(decoder):
        with ExitStack() as files:
            if scorer:
                verify_dir = Path(files.enter_context(TemporaryDirectory()))
                reference = files.enter_context((verify_dir / 'reference').open('w+b'))
                restored = files.enter_context((verify_dir / 'restored').open('w+b'))
            else:
                reference = files.enter_context(TemporaryFile()) if grid_mm else None
                restored = files.enter_context(TemporaryFile()) if grid_mm else None
            batch_sizes = []
            while True:
                item = expected.get(timeout=frame_timeout)
                if item is None:
                    if decoder.stdout.read(1):
                        raise ValueError('extra point data after last batch')
                    break
                ready, rows, scan_starts = item
                actual = decoder.stdout.read(len(rows))
                if len(actual) != len(rows):
                    raise ValueError(f'short tagged map output at frame {stats["received_frames"]}')
                if grid_mm:
                    reference.write(rows)
                    restored.write(actual)
                    if not scorer:
                        batch_sizes.append(len(rows))
                elif set(XYZ_TAG.iter_unpack(actual)) != set(XYZ_TAG.iter_unpack(rows)):
                    raise ValueError(f'wrong tagged map output after {stats["received_frames"]} frames')
                now = time.monotonic()
                ready_lags.append(max(0, now - ready) * 1000)
                full_lags.append((now - scan_starts[0][0]) * 1000)
                for first, rate in scan_starts:
                    lags_by_rate.setdefault(rate, []).append((now - first) * 1000)
                stats['received_frames'] += 1
                stats['delivered_batches'] += len(scan_starts)
                stats['map_points'] += len(rows) // XYZ_TAG.size
                stats['last_delivery_s'] = now - start

            if grid_mm:
                begin = time.monotonic()
                cell_bound = math.sqrt(5) / 4000 if bcc else math.sqrt(3) / 2000
                bound = math.nextafter(cell_bound * grid_mm, math.inf)
                if scorer:
                    reference.flush()
                    restored.flush()
                    csv_text = subprocess.check_output(
                        [scorer, 'tagged', reference.name, restored.name, repr(bound)], text=True)
                    result = next(csv.DictReader(csv_text.splitlines()))
                    counts = ('reference', 'received')
                    errors = ('missing', 'extra', 'reference_duplicates', 'received_duplicates')
                    if (any(int(result[field]) != stats['map_points'] for field in counts) or
                            any(int(result[field]) for field in errors)):
                        raise ValueError(f'whole-map verification failed: {result}')
                    stats['offline_verification_s'] = time.monotonic() - begin
                    stats['map_max_shift_mm'] = 1000 * float(result['max_shift_m'])
                    stats['map_rmse_mm'] = 1000 * float(result['matched_rmse_m'])
                    return
                reference.seek(0)
                restored.seek(0)
                seen = set()
                for index, size in enumerate(batch_sizes):
                    source = list(XYZ_TAG.iter_unpack(reference.read(size)))
                    decoded = list(XYZ_TAG.iter_unpack(restored.read(size)))
                    previous = len(seen)
                    seen.update(decoded)
                    if len(seen) - previous != len(decoded):
                        raise ValueError(f'duplicate tagged point in rounded frame {index}')
                    if compare(source, decoded, bound)['matched'] != len(source):
                        raise ValueError(f'rounded frame {index} exceeds its error bound')
                stats['offline_verification_s'] = time.monotonic() - begin

    with socket.socket() as listener:
        listener.settimeout(frame_timeout)
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        with socket.create_connection(listener.getsockname(), timeout=frame_timeout) as outgoing:
            outgoing.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            incoming, _ = listener.accept()
            encode = [stream, 'encode', mode, '13', str(batch)]
            if grid_mm:
                encode.append(str(grid_mm))
            if revisit:
                encode = [revisit, '13', str(radius_mm), str(grid_mm or 0), str(group), str(flush_ms)]
                if align:
                    encode.append('--align')
                if align_range_mm:
                    encode.append(f'--align-range-mm={align_range_mm}')
                if bcc:
                    encode.append('--bcc-compact' if bcc_compact else '--bcc')
            with incoming, subprocess.Popen(encode, stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE) as encoder, subprocess.Popen(
                         [stream, 'decode', 'map'], stdin=incoming,
                         stdout=subprocess.PIPE) as decoder, ThreadPoolExecutor(2) as pool:
                source = pool.submit(produce, encoder)
                receiver = pool.submit(verify, decoder)
                next_report = math.inf if summary_only else start + 60
                pacer = TcpPacer(mss=mss, packet_overhead=packet_overhead)
                try:
                    while (update := read_map_frame(encoder.stdout)) is not None:
                        frame, records = update
                        expect_frame(records)
                        stats['network_bytes'] += pacer.send(outgoing, frame, include_ack=revisit)
                        now = time.monotonic()
                        if now >= next_report:
                            print(json.dumps({'elapsed_s': int(now-start), **stats}), flush=True)
                            next_report = now + 60
                        if receiver.done():
                            receiver.result()
                    outgoing.shutdown(socket.SHUT_WR)
                    source.result(timeout=12)
                    if input_scans.get(timeout=12) is not None:
                        raise ValueError('undelivered input scans at end of stream')
                    expected.put(None)
                    receiver.result(timeout=None if grid_mm else 12)
                    for role, process in (('sender', encoder), ('receiver', decoder)):
                        stats[f'peak_{role}_rss_kib'] = wait_with_peak_rss(process, timeout=12)
                        if process.returncode:
                            raise subprocess.CalledProcessError(process.returncode, process.args)
                finally:
                    for process in (encoder, decoder):
                        if process.poll() is None:
                            process.terminate()
    assert stats['received_frames'] == stats['queued_frames'] and ready_lags
    assert stats['batches'] == stats['delivered_batches']
    index = math.ceil(0.95 * len(ready_lags)) - 1
    stats['p95_after_batch_ready_ms'] = sorted(ready_lags)[index]
    stats['max_after_batch_ready_ms'] = max(ready_lags)
    stats['p95_from_first_point_ms'] = sorted(full_lags)[index]
    stats['latency_by_rate'] = {rate: {'scans': len(lags), 'p95_from_first_point_ms':
                                    sorted(lags)[math.ceil(0.95 * len(lags)) - 1]}
                                for rate, lags in sorted(lags_by_rate.items())}
    stats['drain_ms'] = 1000 * max(0, stats['last_delivery_s'] - stats['last_ready_s'])
    stats['network_bits_per_observation'] = 8 * stats['network_bytes'] / stats['observed']
    stats['offered_network_mbps'] = 8 * stats['network_bytes'] / stats['last_ready_s'] / 1e6
    print(json.dumps({'elapsed_s': time.monotonic() - start, 'mode': mode,
                      'new_points_per_batch': novel, 'peak_new_points_per_batch': peak_novel,
                      'fixed_input_rate': fixed_rate,
                      'mss': mss, 'packet_overhead_bytes': packet_overhead,
                      'cycle_seconds': None if fixed_rate else cycle_seconds,
                      'peak_seconds': None if fixed_rate else peak_seconds,
                      'grid_mm': grid_mm, 'bcc': bcc, 'bcc_compact': bcc_compact,
                      'radius_mm': radius_mm, 'scans_per_frame': group,
                      'align': bool(align or align_range_mm), 'align_range_mm': align_range_mm,
                      'shift_mm': shift_mm if revisit else None,
                      'synthetic_input': observations is None, 'flush_ms': flush_ms, **stats},
                     indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cloudstream', type=Path)
    parser.add_argument('observations', type=Path, nargs='?',
                        help='packed source capture, defaults to a built-in synthetic surface')
    parser.add_argument('--seconds', type=float, required=True)
    parser.add_argument('--mode', choices=('map', 'map-morton', 'map-grid', 'map-bcc',
                                           'map-bcc-compact', 'revisit'),
                        default='map-morton')
    parser.add_argument('--grid-mm', type=int, help='grid edge in millimeters')
    parser.add_argument('--bcc', action='store_true', help='use a body-centered grid in revisit mode')
    parser.add_argument('--bcc-compact', action='store_true',
                        help='use BCC and try a compact exact lane in revisit mode')
    parser.add_argument('--cloudrevisit', type=Path, help='sender executable for revisit')
    parser.add_argument('--radius-mm', type=int, help='match radius for jittered scans')
    parser.add_argument('--scans-per-frame', type=int, default=1)
    parser.add_argument('--align', action='store_true', help='also estimate coherent scan shifts')
    parser.add_argument('--align-range-mm', type=int,
                        help='allow wider matches only after fitting a coherent translation')
    parser.add_argument('--shift-mm', type=int, help='shift repeated observations on each axis (default 1)')
    parser.add_argument('--flush-ms', type=int, default=0,
                        help='send partial groups when this many milliseconds elapse')
    parser.add_argument('--cloudquality', type=Path,
                        help='verify the complete decoded map with the native tagged scorer')
    parser.add_argument('--stride', type=int, choices=(13, 19), default=19)
    parser.add_argument('--batch', type=int, default=8192)
    parser.add_argument('--new-points', type=int, help='new points per batch after the first')
    parser.add_argument('--peak-new-points', type=int,
                        help='new points per batch during the periodic 1M/s bursts')
    parser.add_argument('--cycle-seconds', type=float, default=15,
                        help='duration of one low/peak rate cycle')
    parser.add_argument('--peak-seconds', type=float, default=2,
                        help='duration of the peak rate at the end of each cycle')
    parser.add_argument('--rate', type=int, choices=(60_000, 1_000_000),
                        help='fixed rate instead of periodic bursts')
    parser.add_argument('--summary-only', action='store_true', help='emit only the final JSON report')
    add_network_options(parser)
    args = parser.parse_args()
    args.bcc = args.bcc or args.bcc_compact
    validate_network_options(parser, args)
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('seconds must be positive and finite')
    if not 32 <= args.batch <= (64 << 20) // XYZ_TAG.size:
        parser.error('batch must be at least 32 points and at most 64 MiB')
    novel = args.batch // 32 if args.new_points is None else args.new_points
    if not 1 <= novel <= args.batch:
        parser.error('new-points must be between 1 and batch')
    if args.peak_new_points is not None and (args.rate or not 1 <= args.peak_new_points <= args.batch):
        parser.error('peak-new-points must be between 1 and batch and requires periodic bursts')
    if not math.isfinite(args.cycle_seconds) or not 0 < args.peak_seconds < args.cycle_seconds:
        parser.error('peak duration must be positive and shorter than one finite cycle')
    if args.grid_mm is not None and not 1 <= args.grid_mm <= 2**28:
        parser.error('grid-mm must be between 1 and 2^28')
    grid_modes = ('map-grid', 'map-bcc', 'map-bcc-compact')
    if args.mode in grid_modes and args.grid_mm is None:
        parser.error(f'{args.mode} requires grid-mm')
    if args.grid_mm is not None and args.mode not in (*grid_modes, 'revisit'):
        parser.error('grid-mm requires a grid mode or revisit')
    if args.bcc and args.mode != 'revisit':
        parser.error('--bcc requires revisit mode')
    if (args.bcc or args.mode in ('map-bcc', 'map-bcc-compact')) and (not args.grid_mm or args.grid_mm % 2):
        parser.error('a body-centered grid requires a positive even grid edge')
    if args.mode == 'revisit':
        if not args.cloudrevisit or args.radius_mm is None or not 2 <= args.radius_mm <= 400:
            parser.error('revisit needs cloudrevisit and radius-mm between 2 and 400 for the jitter fixture')
        if args.align_range_mm is not None and not args.radius_mm <= args.align_range_mm <= 400:
            parser.error('align-range-mm must cover radius-mm and be at most 400 for the jitter fixture')
        shift_mm = 1 if args.shift_mm is None else args.shift_mm
        if shift_mm < 0 or 3 * shift_mm**2 >= (args.align_range_mm or args.radius_mm)**2:
            parser.error('the three-axis fixture shift must fit inside the configured match range')
        if (not 1 <= args.scans_per_frame < 2**32 or
                args.batch * args.scans_per_frame * XYZ_TAG.size > 64 * 1024**2):
            parser.error('a group must contain at least one scan and fit into 64 MiB')
        if not 0 <= args.flush_ms < 2**32:
            parser.error('flush-ms must be an unsigned 32-bit integer')
    elif (args.cloudrevisit or args.radius_mm is not None or args.scans_per_frame != 1 or
          args.align or args.flush_ms or args.align_range_mm is not None or args.shift_mm is not None):
        parser.error('revisit options require revisit mode')
    if args.cloudquality and args.grid_mm is None:
        parser.error('cloudquality requires a rounded map')
    runner(args.seconds, args.mode, args.cloudstream.resolve(), args.observations,
           args.stride, args.batch, novel, args.rate, args.grid_mm,
           revisit=args.cloudrevisit.resolve() if args.cloudrevisit else None,
           radius_mm=args.radius_mm, group=args.scans_per_frame, align=args.align,
           scorer=args.cloudquality.resolve() if args.cloudquality else None,
           flush_ms=args.flush_ms, align_range_mm=args.align_range_mm,
           shift_mm=1 if args.shift_mm is None else args.shift_mm, peak_novel=args.peak_new_points,
           cycle_seconds=args.cycle_seconds, peak_seconds=args.peak_seconds, bcc=args.bcc,
           bcc_compact=args.bcc_compact,
           mss=args.mss, packet_overhead=args.packet_overhead_bytes, summary_only=args.summary_only)


if __name__ == '__main__':
    main()
