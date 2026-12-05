"""Replay a bounded-error Livox stream with all observations, tags and laser IDs."""
import argparse
from bisect import bisect_right
import csv
import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline


RECORD = np.dtype([('xyz', '<f4', 3), ('time', '<u4'), ('reflectivity', 'u1'),
                   ('tag', 'u1'), ('line', 'u1')])
HEADER = struct.Struct('<4sBIHHI')
ANGLE_SCALE = 32767 / np.pi


def pack_lanes(array):
    if not len(array):
        return b''
    return np.ascontiguousarray(array).view('u1').reshape(len(array), -1).T.tobytes()


def read_lanes(buf, pos, count, cols, dtype):
    dtype = np.dtype(dtype)
    width = cols * dtype.itemsize
    data = np.frombuffer(buf, 'u1', count * width, pos).reshape(width, count).T.copy()
    return data.view(dtype).reshape(count, cols), pos + count * width


def tracks(valid, lines):
    result = []
    for laser in np.unique(lines):
        ids = np.flatnonzero(valid & (lines == laser))
        if len(ids):
            result.append(ids)
    return result


def anchors(size, stride):
    return np.unique(np.r_[np.arange(0, size, stride), size - 1])


def angle_range_codes(xyz, groups, stride, step_mm):
    radii, angles = [], []
    for ids in groups:
        p = xyz[ids]
        a = p[anchors(len(p), stride)]
        yaw = np.arctan2(a[:, 1], a[:, 0])
        pitch = np.arctan2(a[:, 2], np.hypot(a[:, 0], a[:, 1]))
        directions = np.rint(np.column_stack((yaw, pitch)) * ANGLE_SCALE).astype(np.int32)
        r = 1000 * np.linalg.norm(p, axis=1)
        codes = np.rint(r / step_mm) if step_mm else np.rint(np.log(r) / np.log(1.3))
        if codes.min() < 0 or codes.max() > 65535:
            raise ValueError('radius out of range')
        radii.append(np.diff(codes.astype(np.int32), prepend=0).astype('<i2')[:, None])
        angles.append(np.diff(directions, axis=0, prepend=np.zeros((1, 2), np.int32)).astype('<i2'))
    if not groups:
        return np.empty((0, 1), '<i2'), np.empty((0, 2), '<i2')
    return np.vstack(radii), np.vstack(angles)


def reconstruct(count, groups, stride, step_mm, radii, angles):
    out = np.zeros((count, 3), '<f4')
    rp = ap = 0
    for ids in groups:
        indices = anchors(len(ids), stride)
        a = angles[ap:ap + len(indices)]
        yaw, pitch = np.cumsum(a, axis=0, dtype=np.int32).astype(np.int16).T / ANGLE_SCALE
        rays = np.column_stack((np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw),
                                np.sin(pitch)))
        if len(indices) >= 4:
            direction = CubicSpline(ids[indices], rays, axis=0)(ids)
        else:
            direction = np.column_stack([np.interp(ids, ids[indices], col) for col in rays.T])
        codes = np.cumsum(radii[rp:rp + len(ids), 0], dtype=np.int32).astype(np.uint16)
        r = codes * float(step_mm) if step_mm else np.power(1.3, codes.astype(float))
        lengths = np.maximum(np.linalg.norm(direction, axis=1), 1e-12)
        out[ids] = direction * (r / (1000 * lengths))[:, None]
        rp += len(ids)
        ap += len(indices)
    return out


class Identities:
    def __init__(self):
        self.source = {}
        self.used = set()
        self.offset = 0

    def reset(self):
        self.source.clear()
        self.used.clear()
        self.offset = 0

    def edits(self, original, proposed, valid):
        # Reserve the input's millimetre lattice for exact fallbacks. A new
        # position can always be sent exactly when its prediction is occupied.
        mm = (np.rint(proposed.astype(float) * 1000) / 1000).astype('<f4')
        on_grid = np.all(mm == proposed, axis=1)
        src = np.ascontiguousarray(original).tobytes()
        dst = proposed.tobytes()
        references, overrides = [], []
        for i in np.flatnonzero(valid).tolist():
            p = src[12*i:12*i+12]
            q = dst[12*i:12*i+12]
            prior = self.source.get(p)
            if prior is not None:
                if q != prior[1]:
                    references.append(struct.pack('<IQ', i, prior[0]))
                continue
            if q != p and (on_grid[i] or q in self.used):
                q = p
                overrides.append(struct.pack('<I', i) + p)
            self.source[p] = (self.offset + i, q)
            self.used.add(q)
        self.offset += len(original)
        return (struct.pack('<II', len(overrides), len(references)) +
                b''.join(overrides) + b''.join(references))


class DecodedHistory:
    def __init__(self):
        self.starts = []
        self.frames = []
        self.offset = 0

    def apply(self, buf, pos, out):
        nfix, nref = struct.unpack_from('<II', buf, pos)
        pos += 8
        for _ in range(nfix):
            index, x, y, z = struct.unpack_from('<I3f', buf, pos)
            out[index] = (x, y, z)
            pos += 16
        for _ in range(nref):
            index, target = struct.unpack_from('<IQ', buf, pos)
            if target >= self.offset + index:
                raise ValueError('forward point reference')
            if target >= self.offset:
                out[index] = out[target - self.offset]
            else:
                block = bisect_right(self.starts, target) - 1
                out[index] = self.frames[block][target - self.starts[block]]
            pos += 12
        if pos != len(buf):
            raise ValueError('unexpected scan data')
        self.starts.append(self.offset)
        self.frames.append(out)
        self.offset += len(out)


def encode(rows, stride, step_mm, cap_m, history, reset):
    if reset:
        history.reset()
    original = rows['xyz']
    xyz = original.astype(float)
    valid = (xyz != 0).any(axis=1)
    groups = tracks(valid, rows['line'])
    radii, angles = angle_range_codes(xyz, groups, stride, step_mm)
    predicted = reconstruct(len(rows), groups, stride, step_mm, radii, angles)
    error = predicted.astype(float) - xyz
    fix = np.abs(error) > .2 * np.abs(xyz)
    over = np.linalg.norm(np.where(fix, 0., error), axis=1) > cap_m
    fix[over] |= np.abs(error[over]) > cap_m / math.sqrt(3)
    flagged = fix.any(axis=1)
    base = np.rint(predicted[flagged].astype(float) * 1000)
    residual = (np.rint(xyz[flagged] * 1000) - base).astype('<i4')
    residual[~fix[flagged]] = 0
    predicted[flagged] = np.where(fix[flagged], (base + residual) / 1000, predicted[flagged])
    predicted[predicted == 0] = 0.0
    zigzag = ((residual << 1) ^ (residual >> 31)).astype('<u4')
    body = b''.join((np.packbits(valid).tobytes(), rows['line'].tobytes(), rows['tag'].tobytes(),
                     pack_lanes(radii), pack_lanes(angles), np.packbits(flagged).tobytes(),
                     np.packbits(fix[flagged].ravel()).tobytes(), pack_lanes(zigzag),
                     history.edits(original, predicted, valid)))
    payload = zlib.compress(body, 6)
    return HEADER.pack(b'RSC1', reset, len(rows), stride, step_mm, len(payload)) + payload


def decode(frame, history):
    magic, reset, n, stride, step_mm, size = HEADER.unpack_from(frame)
    if magic != b'RSC1' or size != len(frame) - HEADER.size:
        raise ValueError('bad scan frame')
    if reset:
        history = DecodedHistory()
    buf = zlib.decompress(frame[HEADER.size:])
    mask_bytes = (n + 7) // 8
    valid = np.unpackbits(np.frombuffer(buf, 'u1', mask_bytes))[:n].astype(bool)
    lines = np.frombuffer(buf, 'u1', n, mask_bytes)
    tags = np.frombuffer(buf, 'u1', n, mask_bytes + n)
    groups = tracks(valid, lines)
    na = sum(len(anchors(len(ids), stride)) for ids in groups)
    radii, pos = read_lanes(buf, mask_bytes + 2*n, int(valid.sum()), 1, '<i2')
    angles, pos = read_lanes(buf, pos, na, 2, '<i2')
    out = reconstruct(n, groups, stride, step_mm, radii, angles)
    flagged = np.unpackbits(np.frombuffer(buf, 'u1', mask_bytes, pos))[:n].astype(bool)
    pos += mask_bytes
    nf = int(flagged.sum())
    axis_bytes = (3*nf + 7) // 8
    axes = np.unpackbits(np.frombuffer(buf, 'u1', axis_bytes, pos))[:3*nf].reshape(nf, 3)
    zigzag, pos = read_lanes(buf, pos + axis_bytes, nf, 3, '<u4')
    residual = (zigzag >> 1).astype(np.int32) ^ -(zigzag & 1).astype(np.int32)
    exact = (np.rint(out[flagged].astype(float)*1000) + residual) / 1000
    out[flagged] = np.where(axes, exact, out[flagged])
    out[out == 0] = 0.0
    history.apply(buf, pos, out)
    return out, tags, lines, history


def read_records(path):
    if path.stat().st_size % RECORD.itemsize:
        raise ValueError('truncated Livox record')
    rows = np.fromfile(path, dtype=RECORD)
    xyz = np.ascontiguousarray(rows['xyz'])
    if not len(rows) or not np.isfinite(xyz).all() or np.max(np.abs(xyz)) > (1 << 28)/1000:
        raise ValueError('input coordinates outside the supported millimetre grid')
    mm = np.ascontiguousarray((np.rint(xyz.astype(float)*1000).astype(np.int32)/1000).astype('<f4'))
    if mm.tobytes() != xyz.tobytes():
        raise ValueError('requires bit-exact millimetre Livox input')
    return rows


def measure(path, stride, step_mm, cap_m):
    rows = read_records(path)
    xyz = np.ascontiguousarray(rows['xyz'])
    meta = json.loads(Path(str(path) + '.json').read_text())
    pos = bits = frame_bytes = unique = restored = merged = split = tag_errors = 0
    ss = max_m = max_relative = 0.
    enc, dec = [], []
    sender = Identities()
    receiver = DecodedHistory()
    for window in meta['samples']:
        start = pos
        decoded = []
        for index, info in enumerate(window['frames']):
            part = rows[pos:pos + info['count']]
            if len(part) != info['count'] or not len(part):
                raise ValueError('bad frame count')
            pos += len(part)
            t0 = time.perf_counter()
            frame = encode(part, stride, step_mm, cap_m, sender, reset=(index == 0))
            t1 = time.perf_counter()
            out, tags, lines, receiver = decode(frame, receiver)
            t2 = time.perf_counter()
            enc.append(1000*(t1-t0))
            dec.append(1000*(t2-t1))
            frame_bytes += len(frame)
            bits += 8*(len(frame) + 40*math.ceil(len(frame)/1460))
            original = part['xyz'].astype(float)
            error = np.abs(out.astype(float) - original)
            dist = np.linalg.norm(error, axis=1)
            restored += len(out)
            tag_errors += int(np.count_nonzero(tags != part['tag']))
            if (tag_errors or not np.array_equal(lines, part['line']) or
                    not np.all(error <= .2*np.abs(original)) or not np.all(dist <= cap_m)):
                raise ValueError('decoded fields or positional error')
            max_m = max(max_m, float(dist.max()))
            relative = np.divide(error, np.abs(original), out=np.zeros_like(error), where=original != 0)
            max_relative = max(max_relative, float(relative.max()))
            ss += float(np.sum(dist**2))
            decoded.append(out)
        p, q = xyz[start:pos], np.vstack(decoded)
        cardinality = len(np.unique(p.view('V12')))
        pairs = np.ascontiguousarray(np.hstack((p, q))).view('V24')
        pair_count = len(np.unique(pairs))
        merged += pair_count - len(np.unique(q.view('V12')))
        split += pair_count - cardinality
        if merged or split:
            raise ValueError('source positions merged or split')
        unique += cardinality
    if pos != len(rows):
        raise ValueError('unused input rows')
    def p95(values):
        return sorted(values)[math.ceil(.95*len(values))-1]
    return dict(dataset=path.stem, anchor_stride=stride, range_step_mm=step_mm, cap_m=cap_m,
                observations=pos, restored=restored, distinct_xyz_across_windows=unique,
                merged_xyz=merged, split_xyz=split, tag_errors=tag_errors, net_bpp=bits/pos,
                frame_bytes=frame_bytes, xyz_tag_line_ratio=14*pos/frame_bytes,
                rmse_m=math.sqrt(ss/pos), max_m=max_m, max_axis_relative=max_relative,
                encode_p95_ms=p95(enc), decode_p95_ms=p95(dec))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--anchor-stride', type=int, default=16)
    parser.add_argument('--range-step-mm', type=int, default=300,
                        help='zero selects geometric range bins with ratio 1.3')
    parser.add_argument('--cap-m', type=float, default=.2)
    args = parser.parse_args()
    if not (1 <= args.anchor_stride <= 65535 and 0 <= args.range_step_mm <= 65535 and args.cap_m >= 0):
        parser.error('invalid stride, range step or error cap')
    writer = None
    for path in args.inputs:
        row = measure(path, args.anchor_stride, args.range_step_mm, args.cap_m)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row)
            writer.writeheader()
        writer.writerow(row)
