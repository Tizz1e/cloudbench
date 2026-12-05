"""Replay packed observations through cloudstream and verify the resulting map."""

import argparse
import csv
import math
import os
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryFile

from map_quality import LIVOX_TAG, XYZ_TAG, compare, load_points


HEADER = struct.Struct('<4sBBBBIIII')
TCP_MSS = 1460
PACKET_OVERHEAD = 40
PROFILES = {'60k': (60_000,), '1M': (1_000_000,),
            'burst': (60_000, 60_000, 1_000_000, 1_000_000)}
FUSED_FIELDS = ('reference', 'received', 'matched', 'missing', 'extra',
                'shifted', 'matched_rmse_m', 'max_shift_m')


def tcp_wire_bytes(size, mss=TCP_MSS, packet_overhead=PACKET_OVERHEAD, include_ack=True):
    segments = (size + mss - 1) // mss
    return size + packet_overhead * segments * (2 if include_ack else 1)


def add_network_options(parser):
    parser.add_argument('--mss', type=int, default=TCP_MSS, help='modeled TCP data bytes per segment')
    parser.add_argument('--packet-overhead-bytes', type=int, default=PACKET_OVERHEAD,
                        help='modeled non-payload bytes per data packet and ACK')


def validate_network_options(parser, args):
    if not 1 <= args.mss <= 65535 or not 0 <= args.packet_overhead_bytes <= 65535:
        parser.error('mss must be in [1, 65535] and packet overhead in [0, 65535]')


def reference_map(data, stride, batch):
    record = {13: XYZ_TAG, 19: LIVOX_TAG}[stride]
    seen = set()
    counts = []
    for offset in range(0, len(data), stride * batch):
        observations = memoryview(data)[offset:offset + stride * batch]
        old_count = len(seen)
        seen.update(record.iter_unpack(observations))
        counts.append((len(observations) // stride, len(seen) - old_count))
    return seen, counts


def wire_sizes(wire, counts, mss=TCP_MSS, tcp_header=PACKET_OVERHEAD):
    offset = 0
    frames = []
    for _, new_points in counts:
        if not new_points:
            frames.append(0)
            continue
        magic, _, _, _, _, width, original, kept, payload = HEADER.unpack_from(wire, offset)
        if magic != b'CLD\x01' or width != 13 or original != new_points or kept != original:
            raise ValueError(f'frame at {offset} disagrees with the reference map')
        size = HEADER.size + payload
        frames.append(tcp_wire_bytes(size, mss, tcp_header, include_ack=False))
        offset += size
    if offset != len(wire):
        raise ValueError(f'expected {offset} wire bytes, got {len(wire)}')
    return frames


def simulate(counts, frames, rates, channel):
    arrival = departure = peak_wait = 0.0
    for index, ((observed, _), size) in enumerate(zip(counts, frames, strict=True)):
        arrival += observed / rates[index % len(rates)]
        if size:
            peak_wait = max(peak_wait, departure - arrival)
            departure = max(departure, arrival) + 8 * size / channel
    return 8 * sum(frames) / arrival / 1e6, peak_wait * 1000, max(departure - arrival, 0) * 1000


def wait_with_peak_rss(process, timeout=None):
    """Reap one POSIX child and return its peak resident memory in KiB."""
    if not hasattr(os, 'wait4') or not (sys.platform.startswith('linux') or sys.platform == 'darwin'):
        process.wait(timeout=timeout)
        return None

    deadline = None if timeout is None else time.monotonic() + timeout
    flags = 0 if deadline is None else os.WNOHANG
    while True:
        pid, status, usage = os.wait4(process.pid, flags)
        if pid:
            process.returncode = os.waitstatus_to_exitcode(status)
            # macOS returns bytes and Linux returns KiB.
            return usage.ru_maxrss // 1024 if sys.platform == 'darwin' else usage.ru_maxrss
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, timeout)
        time.sleep(min(0.01, remaining))


def run_file_codec(command, source, target, measure_rss, stderr=None):
    start = time.perf_counter()
    with subprocess.Popen(command, stdin=source, stdout=target, stderr=stderr) as process:
        if measure_rss:
            peak_kib = wait_with_peak_rss(process)
        else:
            process.wait()
            peak_kib = None
    seconds = time.perf_counter() - start
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return seconds, None if peak_kib is None else peak_kib / 1024


def run_codec(command, data, measure_rss):
    if not measure_rss:
        start = time.perf_counter()
        output = subprocess.check_output(command, input=data)
        return output, time.perf_counter() - start, None

    # wait4 reports the peak for this specific child even after earlier runs.
    # File-backed stdin/stdout let the child complete without draining pipes.
    with TemporaryFile() as source, TemporaryFile() as target:
        source.write(data)
        source.seek(0)
        seconds, peak_mib = run_file_codec(command, source, target, measure_rss)
        target.seek(0)
        return target.read(), seconds, peak_mib


def replay(executable, mode, data, stride, batch, repeats, grid_mm=None,
           measure_rss=False):
    encodings = []
    decodings = []
    encode_rss = []
    decode_rss = []
    encode = [executable, 'encode', mode, str(stride), str(batch)]
    if mode == 'map-grid':
        encode.append(str(grid_mm))
    for _ in range(repeats):
        wire, encode_time, sender = run_codec(encode, data, measure_rss)
        restored, decode_time, receiver = run_codec(
            [executable, 'decode', 'map'], wire, measure_rss)
        encodings.append(encode_time)
        decodings.append(decode_time)
        if measure_rss:
            encode_rss.append(sender)
            decode_rss.append(receiver)
    rss = [max(encode_rss), max(decode_rss)] if measure_rss else []
    return wire, restored, statistics.median(encodings), statistics.median(decodings), rss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cloudstream', type=Path)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--stride', type=int, choices=(13, 19), default=19)
    parser.add_argument('--batch', type=int, default=8192)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--channel-bps', type=int, default=2_000_000)
    parser.add_argument('--grid-mm', type=int, help='also evaluate map-grid at this step')
    parser.add_argument('--measure-rss', action='store_true',
                        help='measure peak encoder and decoder RSS (Linux and macOS)')
    parser.add_argument('--fused-reference', type=Path,
                        help='independent reference map for a single registered input')
    parser.add_argument('--reference-stride', type=int, choices=(13, 19), default=13)
    parser.add_argument('--tolerance-m', type=float, default=0.0)
    parser.add_argument('--max-collision-fraction', type=float,
                        help='fail above (missing + extra) / reference; requires a reference')
    args = parser.parse_args()
    if min(args.batch, args.repeats, args.channel_bps) <= 0:
        parser.error('batch, repeats, and channel-bps must be positive')
    if args.grid_mm is not None and not 1 <= args.grid_mm <= 2**28:
        parser.error('grid-mm must be between 1 and 2^28')
    if args.measure_rss and (not hasattr(os, 'wait4') or
                             not (sys.platform.startswith('linux') or sys.platform == 'darwin')):
        parser.error('measure-rss requires Linux or macOS with wait4')
    if not math.isfinite(args.tolerance_m) or args.tolerance_m < 0:
        parser.error('tolerance-m must be finite and nonnegative')
    limit = args.max_collision_fraction
    if limit is not None and not 0 <= limit <= 1:
        parser.error('max-collision-fraction must be between 0 and 1')
    fused = None
    if args.fused_reference:
        if len(args.inputs) != 1:
            parser.error('fused-reference requires exactly one input capture')
        try:
            fused = load_points(args.fused_reference, args.reference_stride)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if not fused:
            parser.error('fused-reference must contain at least one point')
        if args.tolerance_m:
            fused.sort()
    elif args.tolerance_m or args.reference_stride != 13 or limit is not None:
        parser.error('reference options require --fused-reference')

    writer = csv.writer(sys.stdout)
    header = ['capture', 'mode', 'batch', 'profile', 'observed', 'map_points',
              'app_bytes', 'network_bytes', 'network_bits_per_observation',
              'network_mbps', 'encode_cli_mpps', 'decode_cli_mpps',
              'network_peak_wait_ms', 'network_final_lag_ms']
    if args.measure_rss:
        header += ['encode_peak_rss_mib', 'decode_peak_rss_mib']
    grid_bound = None
    modes = ['map', 'map-morton']
    if args.grid_mm is not None:
        grid_bound = math.nextafter(math.sqrt(3) * args.grid_mm / 2000, math.inf)
        modes.append('map-grid')
        header += ['grid_mm', 'source_shifted', 'source_max_shift_m']
    if fused is not None:
        header += ['fused_tolerance_m', *(f'fused_{field}' for field in FUSED_FIELDS),
                   'fused_collision_fraction']
    writer.writerow(header)
    failed = []
    for source in args.inputs:
        data = source.read_bytes()
        if not data or len(data) % args.stride:
            parser.error(f'{source}: expected complete packed records')
        observed = len(data) // args.stride
        expected, updates = reference_map(data, args.stride, args.batch)
        exact_quality = None
        for mode in modes:
            wire, restored, encode_time, decode_time, rss = replay(
                args.cloudstream.resolve(), mode, data, args.stride, args.batch,
                args.repeats, args.grid_mm, args.measure_rss)
            actual = set(XYZ_TAG.iter_unpack(restored))
            if len(restored) != len(expected) * XYZ_TAG.size or len(actual) != len(expected):
                raise ValueError(f'{source}: {mode} changed the tagged map count or multiplicity')
            grid_mode = mode == 'map-grid'
            columns = []
            if grid_mode:
                decoded = sorted(actual)
                source_quality = compare(sorted(expected), decoded, grid_bound)
                if source_quality['matched'] != len(expected):
                    raise ValueError(f'{source}: {mode} exceeded its source error bound')
                columns += [args.grid_mm, source_quality['shifted'], source_quality['max_shift_m']]
            elif actual != expected:
                raise ValueError(f'{source}: {mode} did not reproduce the exact tagged map')
            elif grid_bound is not None:
                columns += ['', 0, 0.0]
            if fused is not None:
                if grid_mode:
                    quality = compare(fused, decoded, args.tolerance_m)
                else:
                    # The exact modes reproduce the same unordered tagged map.
                    if exact_quality is None:
                        exact_quality = compare(fused, sorted(actual) if args.tolerance_m else actual,
                                                args.tolerance_m)
                    quality = exact_quality
                collision_fraction = (quality['missing'] + quality['extra']) / len(fused)
                if limit is not None and collision_fraction > limit:
                    failed.append(f'{mode} fused collision fraction {collision_fraction:.6g} '
                                  f'exceeds {limit:.6g}')
                columns += [args.tolerance_m, *(quality[field] for field in FUSED_FIELDS),
                            collision_fraction]
            sizes = wire_sizes(wire, updates)
            network = sum(sizes)
            for profile, rates in PROFILES.items():
                rate, peak, end = simulate(updates, sizes, rates, args.channel_bps)
                writer.writerow([source.name, mode, args.batch, profile, observed,
                                 len(expected), len(wire), network, 8 * network / observed,
                                 rate, observed / encode_time / 1e6, len(expected) / decode_time / 1e6,
                                 peak, end, *rss, *columns])
    if failed:
        parser.exit(1, '\n'.join(failed) + '\n')


if __name__ == '__main__':
    main()
