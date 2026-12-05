"""Run official Draco executables and native codecs on identical XYZ blocks."""
import argparse
import csv
import io
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def ply(data):
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'
              'property float x\nproperty float y\nproperty float z\nend_header\n') % (len(data)//12)
    return header.encode()+data


def read_ply(path):
    with open(path,'rb') as src:
        header=[]
        while True:
            line=src.readline()
            if not line or len(header)>1000: raise ValueError('incomplete PLY header')
            line=line.decode('ascii').strip()
            header.append(line)
            if line=='end_header':break
        count=int(next(line.split()[2] for line in header if line.startswith('element vertex ')))
        props=[line.split() for line in header if line.startswith('property')]
        if [p[-1] for p in props[:3]]!=['x','y','z'] or len(props)!=3:
            raise ValueError('expected XYZ-only PLY')
        if 'format ascii 1.0' in header:
            return b''.join(struct.pack('<fff',*map(float,src.readline().split())) for _ in range(count))
        if 'format binary_little_endian 1.0' not in header or any(p[1] not in ('float','float32') for p in props):
            raise ValueError('unsupported PLY representation')
        data=src.read(count*12)
        if len(data)!=count*12:raise ValueError('truncated XYZ')
        return data


def run(cmd, stdin=None):
    begin=time.perf_counter()
    res=subprocess.run(cmd,input=stdin,capture_output=True,check=True)
    return res.stdout,(time.perf_counter()-begin)*1000


class Draco:
    def __init__(self,bits):
        self.bits=bits
        self.name=f'draco-q{bits}'

    def roundtrip(self,xyz,d):
        src,bitstream,rec=(d/name for name in ('input.ply','frame.drc','result.ply'))
        src.write_bytes(ply(xyz))
        _,enc=run(['draco_encoder','-point_cloud','-i',src,'-o',bitstream,'-qp',str(self.bits),'-cl','7'])
        _,dec=run(['draco_decoder','-i',bitstream,'-o',rec])
        return read_ply(rec),bitstream.stat().st_size+24,enc,dec


class Native:
    def __init__(self,exe,name): self.exe,self.name=exe,name

    def roundtrip(self,xyz,d):
        frame,enc=run([self.exe,'encode',self.name,'12',str(len(xyz)//12)],xyz)
        rec,dec=run([self.exe,'decode',self.name],frame)
        return rec,len(frame),enc,dec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('stride',type=int)
    p.add_argument('build',type=Path)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--blocks',type=int,default=0,help='zero means all')
    p.add_argument('--native-only',action='store_true')
    p.add_argument('--bits', type=int, nargs='+', default=[0, 8, 10, 12, 16],
                   help='Draco position quantization bits, 0 disables quantization')
    a=p.parse_args()
    if not a.native_only and not all(shutil.which(exe) for exe in ('draco_encoder','draco_decoder')):
        p.error('requires official draco_encoder and draco_decoder on PATH')
    codecs=[Native(a.build/'cloudstream',n) for n in ('delta','millimeter')]
    if not all(0 <= bits <= 30 for bits in a.bits):
        p.error('Draco quantization bits must be between 0 and 30')
    if not a.native_only:codecs += [Draco(bits) for bits in a.bits]
    if not (a.batch>0 and a.stride>=12):p.error('invalid input layout')
    with tempfile.TemporaryDirectory() as work,a.input.open('rb') as src:
        d=Path(work)
        writer=None
        for idx,rows in enumerate(iter(lambda:src.read(a.stride*a.batch),b'')):
            if a.blocks and idx>=a.blocks:break
            if len(rows)%a.stride:raise ValueError('truncated record')
            xyz=b''.join(rows[i:i+12] for i in range(0,len(rows),a.stride))
            (d/'source.xyzf').write_bytes(xyz)
            for c in codecs:
                rec,size,enc,dec=c.roundtrip(xyz,d)
                (d/'rec.xyzf').write_bytes(rec)
                out,_=run([a.build/'cloudquality',d/'source.xyzf',d/'rec.xyzf'])
                q=next(csv.DictReader(io.StringIO(out.decode())))
                row=dict(block=idx, codec=c.name, frame_bytes=size,bpp=size*96/len(xyz),
                         encode_cli_ms=enc,decode_cli_ms=dec,ordered_byte_exact=xyz==rec,**q)
                if writer is None:
                    writer=csv.DictWriter(sys.stdout,row.keys())
                    writer.writeheader()
                writer.writerow(row)


if __name__ == '__main__':main()
