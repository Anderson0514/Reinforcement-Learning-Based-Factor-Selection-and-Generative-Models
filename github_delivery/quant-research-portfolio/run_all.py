"""Run each demo in its own directory; results are deterministic synthetic examples."""
import argparse
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tests', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for path in sorted(root.glob('0[1-6]-*')):
        cmd = [sys.executable, '-m', 'pytest', '-q', 'tests'] if args.tests else [sys.executable, '-m', 'examples.demo']
        print(path.name, flush=True)
        subprocess.run(cmd, cwd=path, check=True)
