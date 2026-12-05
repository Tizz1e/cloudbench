"""Check packed stream framing over a fragmented local byte stream."""
import os
import random

import struct
import subprocess
import sys
import threading

exe, quality = sys.argv[1:]
rng = random.Random(42)
data = bytearray()
for i in range(321):
    xyz = (0,0,0) if i%5==1 else (i/1000., -i/1000., (i%7)/1000.)
    data.extend(struct.pack('<fffIBBB',*xyz, (2**32-1-12*i),i%255,3,i%4))
for mode in ('millimeter','livox-ray','delta','zstd','raw'):
    for variant in (bytes(data), bytes(data[:19])+struct.pack('<III',0x80000000,0x7fc01234,0x7f800000)+bytes(data[31:])):
        enc=subprocess.run([exe,'encode',mode,'19','31'],input=variant,capture_output=True,check=True)
        rd,wr=os.pipe()
        a=os.fdopen(wr,"wb",buffering=0)
        b=os.fdopen(rd,"rb",buffering=0)
        with a,b,subprocess.Popen([exe,'decode',mode],stdin=b,stdout=subprocess.PIPE) as dec:
            def transmit():
                pos=0
                while pos<len(enc.stdout):
                    size=rng.randint(1,97)
                    a.write(enc.stdout[pos:pos+size])
                    pos+=size
                a.close()
            th=threading.Thread(target=transmit)
            th.start()
            output,_=dec.communicate(timeout=10)
            th.join()
            if dec.returncode or output!=variant:raise RuntimeError('stream roundtrip')
        bad=subprocess.run([exe,'decode',mode],input=enc.stdout[:-1],capture_output=True)
        if not bad.returncode:raise RuntimeError('truncated stream accepted')

# Cross dominant axes and the origin on each laser, including a long gap and channel 255.
directions = [(200, 1, 0), (110, 115, 3), (10, 170, 260), (0, 0, 0),
              (-210, 8, 14), (-211, -8, 12), (0, 0, -180)]
ray_data = bytearray()
for i in range(160):
    p = directions[(i // 4) % len(directions)]
    line = 255 if i % 23 == 0 else i % 4
    ray_data.extend(struct.pack('<fffIBBB', *(v / 1000 for v in p), i, 17, 3, line))
frame = subprocess.check_output([exe, 'encode', 'livox-ray', '19', '160'], input=ray_data)
assert frame[4:6] == bytes((5, 1))
assert subprocess.check_output([exe, 'decode', 'livox-ray'], input=frame) == ray_data
assert subprocess.run([exe, 'decode', 'millimeter'], input=frame, capture_output=True).returncode

import tempfile
with tempfile.TemporaryDirectory() as tmp:
    paths=[os.path.join(tmp,n) for n in ('a','b')]
    for path, xs in zip(paths,[[0,2],[0]]):
        with open(path,'wb') as out:
            for x in xs:out.write(struct.pack('<fff',x,0,0))
    import csv,io,math
    rows=subprocess.check_output([quality,*paths],text=True)
    stats=next(csv.DictReader(io.StringIO(rows)))
    assert math.isclose(float(stats['d1_rmse']),math.sqrt(2),rel_tol=1e-5)
    assert float(stats['hausdorff'])==2 and float(stats['chamfer_mse'])==1
