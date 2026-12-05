"""Paced tagged-map TCP replay with a bounded line-rate emulator."""

import argparse
import json
import math
import queue
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile

from map_quality import LIVOX_TAG, XYZ_TAG, compare
from map_replay import HEADER


CHANNEL_BPS = 2_000_000
MAX_BURST_SECONDS = 1500 * 8 / CHANNEL_BPS


def load_tracks(source, stride, count):
    record = {13: XYZ_TAG, 19: LIVOX_TAG}[stride]
    # Preserve the input order when selecting the fixture's distinct points.
    distinct = {}
    with source.open('rb') as raw:
        while len(distinct) < count and (data := raw.read(stride * 8192)):
            for point in record.iter_unpack(data):
                xyz = point[:3]
                if all(map(math.isfinite, xyz)):
                    key = tuple(round(c * 1000) for c in xyz) + (point[3],)
                    distinct.setdefault(key, point)
                    if len(distinct) == count:
                        break
    if len(distinct) != count:
        raise ValueError(f'expected at least {count} distinct tagged millimeter points')
    return list(distinct.values()), list(distinct)


def runner(seconds, mode, stream, observations, stride, batch, novel, fixed_rate,
           grid_mm):
    chunk = math.ceil(8192 / novel) * novel
    positions, millimeters = load_tracks(observations, stride, batch + chunk)
    seed = millimeters[batch:]
    x, y = zip(*(point[:2] for point in millimeters))
    min_x, max_x = min(x), max(x)
    min_y, max_y = min(y), max(y)
    step_x = max(128_000, max_x - min_x + 1000)
    step_y = max(128_000, max_y - min_y + 1000)
    if any(max(abs(c) for c in point[:3]) >= 8_192_000 for point in millimeters):
        raise ValueError('seed points exceed the exact millimeter range of the generated track')
    repeated = b''.join(XYZ_TAG.pack(*point) for point in positions[:batch - novel])
    first = b''.join(XYZ_TAG.pack(*point) for point in positions[:batch])
    expected = queue.Queue()
    start = time.monotonic()
    stats = {'batches': 0, 'received_frames': 0, 'observed': 0,
             'map_points': 0, 'network_bytes': 0, 'last_ready_s': 0.0,
             'last_delivery_s': 0.0,
             'peak_sender_rss_kib': 0, 'peak_receiver_rss_kib': 0,
             'max_input_lateness_ms': 0.0, 'max_undelivered_batches': 0,
             'offline_verification_s': 0.0}
    ready_lags, full_lags = [], []

    def produce(encoder):
        arrival = 0.0
        index = 0
        with encoder.stdin:
            while arrival < seconds:
                # The last two seconds of every 15-second interval are paced
                # at the peak rate; the rest run at the lower rate.
                rate = fixed_rate or (1_000_000 if arrival % 15 >= 13 else 60_000)
                first_observation = start + arrival
                arrival += batch / rate
                if index == 0:
                    payload = new_points = first
                else:
                    region, part = divmod(index - 1, chunk // novel)
                    dx = step_x * (1 + region % 16)
                    dy = step_y * (region // 16)
                    if max(abs(min_x + dx), abs(max_x + dx), abs(min_y + dy),
                           abs(max_y + dy)) >= 8_192_000:
                        raise ValueError('generated track exceeds its exact millimeter range')
                    new_points = b''.join(
                        XYZ_TAG.pack((x + dx) / 1000, (y + dy) / 1000, z / 1000, tag)
                        for x, y, z, tag in seed[part * novel:(part + 1) * novel])
                    payload = repeated + new_points
                deadline = start + arrival
                time.sleep(max(0.0, deadline - time.monotonic()))
                late = (time.monotonic() - deadline) * 1000
                stats['max_input_lateness_ms'] = max(stats['max_input_lateness_ms'], late)
                stats['batches'] += 1
                stats['observed'] += batch
                stats['last_ready_s'] = arrival
                stats['max_undelivered_batches'] = max(stats['max_undelivered_batches'],
                                                        stats['batches'] - stats['received_frames'])
                expected.put((first_observation, deadline, new_points))
                encoder.stdin.write(payload)
                encoder.stdin.flush()
                index += 1
        expected.put(None)

    def verify(decoder):
        with ExitStack() as files:
            reference = files.enter_context(TemporaryFile()) if grid_mm else None
            restored = files.enter_context(TemporaryFile()) if grid_mm else None
            batch_sizes = []
            while True:
                item = expected.get(timeout=12)
                if item is None:
                    if decoder.stdout.read(1):
                        raise ValueError('extra point data after last batch')
                    break
                first_observation, ready, rows = item
                actual = decoder.stdout.read(len(rows))
                if len(actual) != len(rows):
                    raise ValueError(f'short tagged map output at frame {stats["received_frames"]}')
                if grid_mm:
                    reference.write(rows)
                    restored.write(actual)
                    batch_sizes.append(len(rows))
                elif set(XYZ_TAG.iter_unpack(actual)) != set(XYZ_TAG.iter_unpack(rows)):
                    raise ValueError(f'wrong tagged map output after {stats["received_frames"]} frames')
                now = time.monotonic()
                ready_lags.append(max(0, now - ready) * 1000)
                full_lags.append((now - first_observation) * 1000)
                stats['received_frames'] += 1
                stats['map_points'] += len(rows) // XYZ_TAG.size
                stats['last_delivery_s'] = now - start

            if grid_mm:
                begin = time.monotonic()
                reference.seek(0)
                restored.seek(0)
                bound = math.nextafter(math.sqrt(3) * grid_mm / 2000, math.inf)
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

    def sample_rss(encoder, decoder):
        output = subprocess.check_output(['ps', '-o', 'pid=,rss=', '-p',
                                          f'{encoder.pid},{decoder.pid}'], text=True)
        memory = dict(tuple(map(int, row.split())) for row in output.splitlines())
        for key, pid in [('peak_sender_rss_kib', encoder.pid),
                         ('peak_receiver_rss_kib', decoder.pid)]:
            stats[key] = max(stats[key], memory.get(pid, 0))

    with socket.socket() as listener:
        listener.settimeout(12)
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        with socket.create_connection(listener.getsockname(), timeout=12) as outgoing:
            outgoing.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            incoming, _ = listener.accept()
            encode = [stream, 'encode', mode, '13', str(batch)]
            if grid_mm:
                encode.append(str(grid_mm))
            with incoming, subprocess.Popen([stream, 'decode', 'map'], stdin=incoming,
                                             stdout=subprocess.PIPE) as decoder, subprocess.Popen(
                         encode, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE) as encoder, ThreadPoolExecutor(2) as pool:
                source = pool.submit(produce, encoder)
                receiver = pool.submit(verify, decoder)
                next_sample = start + 2
                next_report = start + 60
                departure = start
                try:
                    while prefix := encoder.stdout.read(HEADER.size):
                        payload_size = HEADER.unpack(prefix)[-1]
                        payload = encoder.stdout.read(payload_size)
                        if len(payload) != payload_size:
                            raise ValueError('short frame')
                        length = len(payload) + HEADER.size
                        network = length + 40 * math.ceil(length / 1460)
                        # Credit at most one segment across sleeps. Scheduling
                        # delays won't be added to every frame during overload.
                        now = time.monotonic()
                        departure = max(departure, now - MAX_BURST_SECONDS)
                        departure += 8 * network / CHANNEL_BPS
                        if departure > now:
                            time.sleep(departure - now)
                        outgoing.sendall(prefix + payload)
                        stats['network_bytes'] += network
                        now = time.monotonic()
                        if now >= next_sample:
                            sample_rss(encoder, decoder)
                            next_sample = now + 5
                        if now >= next_report:
                            print(json.dumps({'elapsed_s': int(now-start), **stats}), flush=True)
                            next_report = now + 60
                        if receiver.done():
                            receiver.result()
                    outgoing.shutdown(socket.SHUT_WR)
                    source.result(timeout=12)
                    receiver.result(timeout=None if grid_mm else 12)
                    assert encoder.wait(timeout=12) == decoder.wait(timeout=12) == 0
                finally:
                    for process in (encoder, decoder):
                        if process.poll() is None:
                            process.terminate()
    assert stats['received_frames'] == stats['batches'] and ready_lags
    index = math.ceil(0.95 * len(ready_lags)) - 1
    stats['p95_after_batch_ready_ms'] = sorted(ready_lags)[index]
    stats['max_after_batch_ready_ms'] = max(ready_lags)
    stats['p95_from_first_point_ms'] = sorted(full_lags)[index]
    stats['drain_ms'] = 1000 * max(0, stats['last_delivery_s'] - stats['last_ready_s'])
    stats['network_bits_per_observation'] = 8 * stats['network_bytes'] / stats['observed']
    print(json.dumps({'elapsed_s': time.monotonic() - start, 'mode': mode,
                      'new_points_per_batch': novel, 'fixed_input_rate': fixed_rate,
                      'grid_mm': grid_mm, **stats}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cloudstream', type=Path)
    parser.add_argument('observations', type=Path)
    parser.add_argument('--seconds', type=float, required=True)
    parser.add_argument('--mode', choices=('map', 'map-morton', 'map-grid'), default='map-morton')
    parser.add_argument('--grid-mm', type=int, help='explicit rounding step for map-grid')
    parser.add_argument('--stride', type=int, choices=(13, 19), default=19)
    parser.add_argument('--batch', type=int, default=8192)
    parser.add_argument('--new-points', type=int, help='new points per batch after the first')
    parser.add_argument('--rate', type=int, choices=(60_000, 1_000_000),
                        help='fixed rate instead of periodic bursts')
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('seconds must be positive and finite')
    if not 32 <= args.batch <= (64 << 20) // XYZ_TAG.size:
        parser.error('batch must be at least 32 points and at most 64 MiB')
    novel = args.batch // 32 if args.new_points is None else args.new_points
    if not 1 <= novel <= args.batch:
        parser.error('new-points must be between 1 and batch')
    if args.mode == 'map-grid':
        if args.grid_mm is None or not 1 <= args.grid_mm <= 2**28:
            parser.error('map-grid requires a grid-mm between 1 and 2^28')
    elif args.grid_mm is not None:
        parser.error('grid-mm requires map-grid mode')
    runner(args.seconds, args.mode, args.cloudstream.resolve(), args.observations,
           args.stride, args.batch, novel, args.rate, args.grid_mm)


if __name__ == '__main__':
    main()
