"""Time the bounded-error scan codec over a paced local TCP connection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
from queue import Queue
import socket
import sys
import time

import numpy as np
from ray_scan import HEADER, Identities, DecodedHistory, encode, decode, read_records


def transmit(sock, frames, bytes_per_second):
    total = 0
    with sock:
        for frame in iter(frames.get, None):
            deadline = time.monotonic()
            for first in range(0, len(frame), 1460):
                piece = frame[first:first + 1460]
                deadline += len(piece) / bytes_per_second
                time.sleep(max(0, deadline - time.monotonic()))
                sock.sendall(piece)
            total += len(frame)
    return total


def receive(sock, source, spans):
    history = DecodedHistory()
    completed = []
    with sock, sock.makefile('rb') as stream:
        for _, first, last in spans:
            prefix = stream.read(HEADER.size)
            payload = stream.read(HEADER.unpack(prefix)[-1])
            out, tags, lines, history = decode(prefix + payload, history)
            completed.append(time.monotonic())
            expected = source[first:last]
            xyz = expected['xyz'].astype(float)
            errors = np.abs(out.astype(float) - xyz)
            if (not np.array_equal(tags, expected['tag']) or not np.array_equal(lines, expected['line'])
                    or not np.all(errors <= .2 * np.abs(xyz))
                    or not np.all(np.linalg.norm(errors, axis=1) <= .2)):
                raise ValueError('TCP replay output differs from the requested fidelity')
    return completed


def replay(source, spans, rate, channel_bps):
    frames = Queue()
    sender = Identities()
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        client = socket.create_connection(listener.getsockname())
        server, _ = listener.accept()
    with ThreadPoolExecutor(max_workers=2) as pool:
        tx = pool.submit(transmit, client, frames, channel_bps / 8)
        rx = pool.submit(receive, server, source, spans)
        start = time.monotonic()
        try:
            for reset, first, last in spans:
                time.sleep(max(0, start + last / rate - time.monotonic()))
                frames.put(encode(source[first:last], 16, 300, .2, sender, reset))
        finally:
            frames.put(None)
        total, completed = tx.result(), rx.result()
    latency = [t - (start + first / rate) for t, (_, first, _) in zip(completed, spans)]
    elapsed = completed[-1] - start
    return dict(input_pps=rate, app_limit_bps=channel_bps, points=len(source), frame_bytes=total,
                elapsed_s=elapsed, final_lag_s=elapsed - len(source)/rate,
                e2e_p95_s=sorted(latency)[math.ceil(.95*len(latency))-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--rates', nargs='+', type=int, default=[60000, 200000, 1000000])
    parser.add_argument('--channel-bps', type=int, default=2000000)
    args = parser.parse_args()
    if args.channel_bps <= 0 or min(args.rates) <= 0:
        parser.error('rates must be positive')
    source = read_records(args.input)
    spans = []
    first = 0
    for window in json.loads(Path(str(args.input) + '.json').read_text())['samples']:
        for i, frame in enumerate(window['frames']):
            last = first + frame['count']
            spans.append((i == 0, first, last))
            first = last
    if not spans or first != len(source):
        raise ValueError('metadata count mismatch')
    writer = None
    for rate in args.rates:
        row = dict(dataset=args.input.stem, **replay(source, spans, rate, args.channel_bps))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row)
            writer.writeheader()
        writer.writerow(row)
