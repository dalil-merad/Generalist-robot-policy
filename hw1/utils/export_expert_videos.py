"""Export complete expert image sequences for the selected HW1 evaluation tasks."""
import argparse
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np
from omegaconf import OmegaConf
import pyarrow as pa

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.evaluate_matched_libero import digest, read_columns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--arrow-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    cfg = OmegaConf.load(Path(manifest['source_run'])/'effective_config.yaml')
    root = args.arrow_dir or (Path.home()/'.cache/huggingface/datasets'/
        manifest['dataset'].replace('/', '___')/'default/0.0.0'/manifest['dataset_revision'])
    goals, terminals = read_columns(root, manifest['dataset_rows'])
    episode_ids = np.concatenate(([0], np.cumsum(terminals[:-1]))).astype(int)
    ids = np.unique(episode_ids)
    shuffled = np.random.default_rng(cfg.dataset.split_seed).permutation(ids)
    n_val = min(len(ids)-1, max(1, int(np.ceil(len(ids)*cfg.dataset.validation_fraction))))
    validation = set(shuffled[:n_val].tolist())
    exports = []
    for task in manifest['tasks']:
        candidates = []
        for episode in ids:
            rows = np.flatnonzero(episode_ids == episode)
            if episode in validation or not terminals[rows[-1]]:
                continue
            if all(goals[i] == task['instruction'] for i in rows):
                candidates.append((int(rows[0]), int(rows[-1]), int(episode)))
        if not candidates:
            raise ValueError(f'No complete single-instruction training episode: {task["instruction"]}')
        start, end, episode = min(candidates)
        exports.append({'instruction': task['instruction'], 'bddl_file': task['bddl_file'],
                        'row_start': start, 'row_end_inclusive': end,
                        'episode_id': episode, 'split': 'train', 'frames': end-start+1,
                        'video': Path(task['bddl_file']).stem+'.mp4'})
    args.output.mkdir(parents=True, exist_ok=False)
    # Read image values only for the three chosen episodes, not the whole dataset.
    frames = {item['video']: [] for item in exports}
    goal_images = {}
    offset = 0
    for path in sorted(root.glob('*.arrow')):
        with pa.memory_map(str(path), 'r') as source:
            for batch in pa.ipc.open_stream(source):
                for item in exports:
                    start = max(offset, item['row_start'])
                    end = min(offset+batch.num_rows, item['row_end_inclusive']+1)
                    if start >= end:
                        continue
                    column = batch.column(batch.schema.get_field_index('img'))
                    frames[item['video']].extend(np.asarray(column[i-offset].as_py(), dtype=np.uint8)
                                                for i in range(start, end))
                    if item['video'] not in goal_images:
                        goal = batch.column(batch.schema.get_field_index('goal_img'))
                        goal_images[item['video']] = np.asarray(goal[start-offset].as_py(), dtype=np.uint8)
                offset += batch.num_rows
    for item in exports:
        sequence = frames[item['video']]
        if len(sequence) != item['frames']:
            raise ValueError('Missing source frames')
        path = args.output/item['video']
        imageio.mimsave(path, sequence, fps=20, codec='libx264', quality=9)
        # Decode to verify the video is usable and every source frame was encoded.
        reader = imageio.get_reader(path)
        assert reader.count_frames() == item['frames']
        reader.close()
        imageio.imwrite(path.with_suffix('.goal.png'), goal_images[item['video']])
        item['sha256'] = digest(path)
        item['image_shape'] = list(sequence[0].shape)
        print(f'{path}: {len(sequence)} frames', flush=True)
    metadata = {'dataset': manifest['dataset'], 'dataset_revision': manifest['dataset_revision'],
                'selection': 'Earliest complete single-instruction episode in the training split per task',
                'fps': 20, 'playback_note': 'Assumed playback FPS; no-op timesteps were removed upstream. Not original wall-clock duration.',
                'source': 'Recorded demonstration images; no simulator replay or extra image transform',
                'success_note': 'Terminal flags mark episode ends; simulator success is not independently verified.',
                'evaluation_manifest_sha256': digest(args.manifest), 'demonstrations': exports}
    (args.output/'demonstrations.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (args.output/'README.md').write_text(
        '# Expert demonstration references\n\n'
        'One complete recorded training demonstration for each of the three selected evaluation instructions. '
        'Videos preserve the original 64×64 RGB frames and orientation. Each `.goal.png` is the dataset goal image. '
        'These are dataset recordings, not simulator replays from the policy evaluation starting states.\n\n'
        'Playback is 20 FPS for consistency with policy videos; the no-noop dataset lacks timing metadata, '
        'so playback duration is not the original demonstration duration. '
        'A terminal flag does not independently verify task success. '
        'See `demonstrations.json` for exact inclusive row ranges, training split membership, and hashes.\n')


if __name__ == '__main__':
    main()
