"""Connect FreeArtGS's selected examples to the shared experiment coordinator."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys

from common import METHOD, REPO, ROOT, select_samples


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--dataset', default='our')
    parser.add_argument('--samples', default='')
    parser.add_argument('--python')
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('-h', '--help', action='store_true')
    args, remaining = parser.parse_known_args()
    coordinator = ROOT / 'process-observatory/experiment_manager.py'
    python = METHOD / '.venv/bin/python'
    if args.dataset != 'our':
        raise ValueError('This runner is configured for --dataset our')
    if args.python and Path(args.python).absolute() != python:
        raise ValueError('Use the validated FreeArtGS .venv interpreter; activate setup_env.sh')
    rows = select_samples(args.samples) if not args.help else []
    if not re.fullmatch(r'\d+(,\d+)*', args.gpus):
        raise ValueError('Use numeric GPU IDs, for example --gpus 0,1')
    if len(set(args.gpus.split(','))) != len(args.gpus.split(',')):
        raise ValueError('GPU IDs must be unique')
    if not args.dry_run and not args.help:
        sys.path.insert(0, str(ROOT / 'process-observatory'))
        from gpu_preflight import check_gpus
        check_gpus(args.gpus, str(python))
        # Warm first-use kernels serially. GSplat 0.1.11 removes its own JIT
        # locks; concurrent first-use builds in worker processes are unsafe.
        cache = Path(os.environ['TORCH_EXTENSIONS_DIR'])
        cache.mkdir(parents=True, exist_ok=True)
        with (cache / '.runner-warm.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            code = ('import sys; sys.path.insert(0,sys.argv[1]); '
                    'from check_environment import probe; from pathlib import Path; '
                    'print(probe(sys.argv[2],Path.cwd(),Path("checkpoints").resolve()))')
            for name in ('gsplat', 'nerfacc'):
                subprocess.run([str(python), '-c', code, str(METHOD / 'environment'), name],
                               cwd=REPO, check=True,
                               env={**os.environ, 'CUDA_VISIBLE_DEVICES': args.gpus.split(',')[0]})
    command = [sys.executable, str(coordinator), '--method-dir', str(METHOD), '--organized-outputs',
               '--dataset', args.dataset, '--gpus', args.gpus, '--python', str(python), *remaining]
    if rows:
        command += ['--samples', ','.join(row['sample_id'] for row in rows)]
    if args.dry_run:
        command.append('--dry-run')
    if args.help:
        print('FreeArtGS: eleven prepared our assets; default selection is all eleven.', flush=True)
        command.append('--help')
    os.execv(sys.executable, command)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print('FreeArtGS launch error:', error, file=sys.stderr)
        sys.exit(2)
