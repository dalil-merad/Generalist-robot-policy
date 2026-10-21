"""Evaluate completed HW1 runs sequentially at a shared training budget."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

DATA_DIR = Path(__file__).resolve().parents[2] / 'data'
NAMES = ['q1_continuous', 'q1_discrete', 'q2_encoding128', 'q2_encoding256',
         'q3_character512', 'q3_t5', 'q4_history2', 'q5_chunk4', 'q5_chunk8']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path,
                        help='Checkpoint directory (default: search data/hw1 and data)')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--step', type=int, default=10000)
    parser.add_argument('--names', nargs='+', choices=NAMES, default=NAMES)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--smoke-steps', type=int)
    parser.add_argument('--video', action='store_true', help='Save one MP4 per evaluation episode')
    args = parser.parse_args()
    run_roots = [args.run_root] if args.run_root else [DATA_DIR/'hw1', DATA_DIR]
    output_root = args.run_root or DATA_DIR/'hw1'
    selected = {}
    for name in args.names:
        candidates = []
        for metrics in (path for root in run_roots for path in (root/name).glob('*/metrics.jsonl')):
            rows = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
            checkpoint = metrics.parent/'checkpoints'/f'step_{args.step:06d}.pth'
            if rows and rows[-1]['iteration'] >= args.step and checkpoint.is_file():
                candidates.append(checkpoint)
        if not candidates:
            parser.error(f'No trained checkpoint at step {args.step} for {name}')
        selected[name] = max(candidates, key=lambda checkpoint: checkpoint.parents[1].name)
    for name, checkpoint in selected.items():
        output = output_root/'matched_libero_results'/name/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        cmd = [sys.executable, str(Path(__file__).resolve().with_name('evaluate_matched_libero.py')), 'run',
               '--checkpoint', str(checkpoint), '--manifest', str(args.manifest),
               '--device', args.device, '--output', str(output)]
        if args.smoke_steps is not None:
            cmd += ['--smoke-steps', str(args.smoke_steps)]
        if args.video:
            cmd += ['--video']
        print(name, cmd, flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)  # Stop queue on failure; preserve partial records.


if __name__ == '__main__':
    main()
