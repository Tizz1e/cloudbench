"""Build Cloudbench in Release and run unit and loopback TCP tests."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument('--build-dir', type=Path, default=root / 'build')
    parser.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('jobs must be positive')
    build = args.build_dir.resolve()
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    try:
        subprocess.run(
            ['cmake', '-S', root, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
             '-DBUILD_TESTING=ON', '-DCLOUDBENCH_TCP_TESTS=ON',
             f'-DPython3_EXECUTABLE={sys.executable}'], env=env, check=True)
        subprocess.run(
            ['cmake', '--build', build, '--config', 'Release',
             '--parallel', str(args.jobs)], env=env, check=True)
        subprocess.run(
            ['ctest', '--test-dir', build, '--build-config', 'Release',
             '--output-on-failure'], env=env, check=True)
    except OSError as error:
        parser.exit(1, f'{error}\n')
    except subprocess.CalledProcessError as error:
        return error.returncode


if __name__ == '__main__':
    sys.exit(main())
