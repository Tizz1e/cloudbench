"""Check capture framing, compression, TCP transport and map scoring."""

import csv
import json
import socket
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


LIVOX = struct.Struct('<fff5xBx')
XYZ_TAG = struct.Struct('<fffB')


def send_over_tcp(wire, decoder):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        listener.settimeout(5)
        with socket.create_connection(listener.getsockname(), timeout=5) as sender:
            receiver, _ = listener.accept()
            with receiver:
                # This small fixture fits in the socket buffer before decoding.
                for start in range(0, len(wire), 17):
                    sender.sendall(wire[start:start + 17])
                sender.shutdown(socket.SHUT_WR)
                return subprocess.check_output(
                    [decoder, 'decode', 'map'], stdin=receiver, timeout=5)


def run(converter, paced_replay, encoder, decoder, scorer):
    anchors = [((i % 8) * 0.04 + 0.001, (i // 8) * 0.05, 0.0, i % 2)
               for i in range(64)]
    new = [(1.0, 0.0, 0.0, 1), (*anchors[0][:3], 2)]
    shifted = [(x + 0.006, y, z, tag) for x, y, z, tag in anchors]
    scans = [anchors, shifted + new, [], anchors + new]
    expected = anchors + new

    with TemporaryDirectory() as work:
        work = Path(work)
        capture = work / 'capture.livox'
        metadata = work / 'scans.json'
        reference = work / 'reference.xyz13'
        received = work / 'received.xyz13'
        capture.write_bytes(b''.join(LIVOX.pack(*point) for scan in scans for point in scan))
        log_dates = (1_000_000_000, 1_008_000_000, 1_009_000_000, 1_026_000_000)
        metadata.write_text(json.dumps({'frames': [
            {'count': len(scan), 'log_ns': stamp} for scan, stamp in zip(scans, log_dates)]}))
        reference.write_bytes(b''.join(XYZ_TAG.pack(*point) for point in expected))

        framed = subprocess.check_output(
            [sys.executable, converter, capture, metadata, '--stride', '19'], timeout=5)
        wire = subprocess.check_output(
            [encoder, '19', '3', '5', '2', '25', '--align-range-mm=8'],
            input=framed, timeout=5)
        received.write_bytes(send_over_tcp(wire, decoder))
        output = subprocess.check_output(
            [scorer, 'tagged', reference, received, '0.00434'], timeout=5, text=True)
        result = next(csv.DictReader(output.splitlines()))

        replay = [sys.executable, paced_replay, encoder, decoder, capture, metadata,
                  '--align-range-mm', '8', '--scans-per-frame', '2',
                  '--fused-reference', reference, '--cloudquality', scorer,
                  '--max-collision-fraction', '0']
        paced = [*replay, '--rate', '10000']
        report = json.loads(subprocess.check_output([*paced, '--tolerance-m', '0.00434'], timeout=5))
        assert report['observations'] == sum(map(len, scans))
        assert report['map_points'] == len(expected)
        assert report['quality']['matched'] == len(expected)
        assert report['quality']['collision_fraction'] == 0
        assert report['p95_from_first_point_ms'] > 0 and report['network_bytes'] > report['app_bytes']
        bcc = json.loads(subprocess.check_output(
            [*paced, '--grid-mm', '14', '--bcc', '--tolerance-m', '0.008',
             '--mss', '1200', '--packet-overhead-bytes', '64'], timeout=5))
        assert bcc['bcc'] and bcc['quality']['matched'] == len(expected)
        assert bcc['quality']['received_duplicates'] == 0
        assert bcc['network_bytes'] - bcc['app_bytes'] == 2 * 64 * bcc['frames']
        compact = json.loads(subprocess.check_output(
            [*paced, '--grid-mm', '14', '--bcc-compact', '--tolerance-m', '0.008'], timeout=5))
        assert compact['bcc_compact'] and compact['quality']['matched'] == len(expected)
        rejected = subprocess.run(paced, capture_output=True, timeout=5, text=True)
        assert rejected.returncode == 1 and 'collision_fraction' in rejected.stderr
        assert json.loads(rejected.stdout)['quality']['missing'] > 0
        overloaded = subprocess.run(
            [*replay, '--rate', '1000000000', '--tolerance-m', '0.00434', '--require-channel-fit'],
            capture_output=True, timeout=5, text=True)
        assert overloaded.returncode == 1 and 'offered_network_mbps' in overloaded.stderr
        timing = json.loads(subprocess.check_output(
            [*replay, '--timestamp-field', 'log_ns', '--tolerance-m', '0.00434'], timeout=5))
        assert timing['input_duration_s'] == 0.026 and timing['input_rate'] is None
        assert timing['p95_from_first_scan_ms'] > 0 and timing['quality']['matched'] == len(expected)
        broken_time = subprocess.run([*replay, '--timestamp-field', 'timebase'],
                                     capture_output=True, timeout=5, text=True)
        assert broken_time.returncode == 2 and 'ordered nanosecond timestamps' in broken_time.stderr
        if report['peak_sender_rss_kib'] and report['peak_receiver_rss_kib']:
            memory = subprocess.run([*paced, '--tolerance-m', '0.00434', '--max-rss-mib', '0.001'],
                                    capture_output=True, timeout=5, text=True)
            assert memory.returncode == 1 and 'peak_sender_rss_mib' in memory.stderr
        missing = work / 'missing-executable'
        for commands in ((missing, decoder), (encoder, missing)):
            failed = subprocess.run(
                [sys.executable, paced_replay, *commands, capture, metadata, '--rate', '10000'],
                capture_output=True, timeout=5, text=True)
            assert failed.returncode == 2 and 'missing-executable' in failed.stderr

    if any(int(result[key]) != len(expected) for key in ('reference', 'received', 'matched')):
        raise ValueError(f'TCP round-trip count mismatch: {result}')
    if any(int(result[key]) for key in ('missing', 'extra', 'received_duplicates')):
        raise ValueError(f'TCP round-trip map mismatch: {result}')
    print(f'TCP round trip delivered {len(expected)} tagged points, {len(wire)} frame bytes')


if __name__ == '__main__':
    run(*sys.argv[1:])
