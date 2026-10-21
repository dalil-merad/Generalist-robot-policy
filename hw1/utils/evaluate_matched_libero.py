"""Prepare an auditable task match, then evaluate checkpoints on standard resets.

Preparation reads only instruction/terminal columns, never materializes images.
Ambiguous instructions are excluded rather than assigned to an arbitrary scene.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from omegaconf import OmegaConf

HW1 = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(HW1))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def instruction_key(value):
    return ' '.join(value.lower().split())


def select_tasks(tasks, count, seed):
    if not 1 <= count <= len(tasks):
        raise ValueError(f'Task count must be between 1 and {len(tasks)}')
    indices = sorted(np.random.default_rng(seed).choice(len(tasks), size=count, replace=False).tolist())
    return [tasks[i] for i in indices]


def read_columns(arrow_dir, limit):
    import pyarrow as pa
    instructions, terminal = [], []
    for path in sorted(Path(arrow_dir).glob('*.arrow')):
        with pa.memory_map(str(path), 'r') as source:
            for batch in pa.ipc.open_stream(source):
                names = batch.schema.names
                if 'goal_text_full' not in names:
                    raise ValueError('Dataset must preserve full instructions')
                key = 'terminal' if 'terminal' in names else 'terminated'
                instructions.extend(batch.column(names.index('goal_text_full')).to_pylist())
                terminal.extend(batch.column(names.index(key)).to_pylist())
    if not instructions:
        raise ValueError('No dataset Arrow shards found')
    return instructions[:limit], np.asarray(terminal[:limit]).reshape(-1).astype(bool)


def match_tasks(instructions, terminals, cfg, bddl_root):
    episode_ids = np.concatenate(([0], np.cumsum(terminals[:-1]))).astype(int)
    ids = np.unique(episode_ids)
    if len(ids) < 2:
        raise ValueError('Need at least two demonstration episodes')
    shuffled = np.random.default_rng(cfg.dataset.split_seed).permutation(ids)
    n_val = min(len(ids)-1, max(1, int(np.ceil(len(ids)*cfg.dataset.validation_fraction))))
    validation = set(shuffled[:n_val].tolist())
    train_counts, all_counts = Counter(), Counter()
    for episode in ids:
        goals = {instruction_key(instructions[i]) for i in np.flatnonzero(episode_ids == episode)
                 if instructions[i].strip()}
        for goal in goals:
            all_counts[goal] += 1
            if episode not in validation:
                train_counts[goal] += 1
    candidates = defaultdict(list)
    for path in sorted(Path(bddl_root).glob('*/*.bddl')):
        found = re.search(r'\(:language\s+([^)]*)\)', path.read_text())
        if found:
            candidates[instruction_key(found[1])].append(path)
    tasks, excluded = [], []
    for goal, count in sorted(all_counts.items()):
        matches = candidates[goal]
        if not train_counts[goal] or len(matches) != 1:
            excluded.append({'instruction': goal, 'train_episodes': train_counts[goal],
                             'reason': 'validation_only' if not train_counts[goal] else
                             ('ambiguous_scene' if matches else 'no_exact_match'),
                             'candidates': [str(p.relative_to(bddl_root)) for p in matches]})
            continue
        path = matches[0]
        tasks.append({'instruction': goal, 'bddl_file': str(path.relative_to(bddl_root)),
                      'bddl_sha256': digest(path), 'train_episodes': train_counts[goal],
                      'dataset_episodes': count})
    return tasks, excluded, validation


def prepare(args):
    run_dir = args.run_dir.resolve()
    cfg = OmegaConf.load(run_dir / 'effective_config.yaml')
    if cfg.dataset.num_episodes != 0 or cfg.dataset.download_all:
        raise ValueError('This reconstruction supports the static Hugging Face buffer used for HW1 runs')
    arrow_dir = args.arrow_dir
    if arrow_dir is None:
        repo = cfg.dataset.to_name.replace('/', '___')
        matches = sorted((Path.home()/'.cache/huggingface/datasets'/repo).glob('default/*/*/dataset_info.json'))
        if len(matches) != 1:
            raise ValueError('Pass --arrow-dir to select the exact cached dataset revision')
        arrow_dir = matches[0].parent
    info = json.loads((arrow_dir/'dataset_info.json').read_text())
    if info['dataset_name'] != cfg.dataset.to_name.split('/')[-1]:
        raise ValueError('Cached dataset name differs from run configuration')
    instructions, terminals = read_columns(arrow_dir, int(cfg.dataset.buffer_size))
    bddl_root = args.libero_root/'libero/libero/bddl_files'
    init_root = args.libero_root/'libero/libero/init_files'
    tasks, excluded, validation = match_tasks(instructions, terminals, cfg, bddl_root)
    if not tasks:
        raise ValueError('No unambiguous training-task matches')
    # Check the reconstructed split against the saved frozen-evaluation manifest.
    frozen = json.loads((run_dir/'evaluation_samples.json').read_text())
    for split, payload in frozen['splits'].items():
        for episode in np.asarray(payload['episode_ids']).reshape(-1):
            if (int(episode) in validation) != (split == 'val'):
                raise ValueError('Reconstructed split does not match saved evaluation samples')
    eligible_count = len(tasks)
    tasks = select_tasks(tasks, args.task_count, args.selection_seed)
    import torch
    for task in tasks:
        init_file = Path(task['bddl_file']).with_suffix('.init')
        path = init_root/init_file
        states = torch.load(path, weights_only=False)
        if len(states) < args.initial_states:
            raise ValueError(f'Not enough initial states: {path}')
        task.update(init_file=str(init_file), init_sha256=digest(path),
                    init_state_ids=list(range(args.initial_states)))
    manifest = {'protocol': 'hw1_matched_standard_states_v1',
                'description': 'Unique instruction matches exposed in training episode groups; bundled standard starting states, not recovered training scenes; overlap with source demonstration states is unknown. Weights count training groups containing each instruction, not verified source trajectories.',
                'dataset': cfg.dataset.to_name, 'dataset_revision': arrow_dir.name,
                'source_run': str(run_dir), 'dataset_rows': len(instructions),
                'split_seed': int(cfg.dataset.split_seed),
                'validation_fraction': float(cfg.dataset.validation_fraction),
                'buffer_size': int(cfg.dataset.buffer_size),
                'task_selection': {'method': 'uniform_without_replacement',
                                   'seed': args.selection_seed, 'eligible_count': eligible_count,
                                   'selected_count': len(tasks)},
                'horizon': args.horizon, 'seed': 1337,
                'goal_mode': 'text_only', 'image_transform': 'rotate_180',
                'pose_rotation': 'axis_angle', 'actions': 'xyz_rotation_unchanged_gripper_1_minus_2_clipped_openness',
                'tasks': tasks, 'excluded': excluded}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'{len(tasks)} tasks selected from {eligible_count} eligible matches; {len(excluded)} unmatched/ambiguous/validation-only instructions; '
          f'{len(tasks)*args.initial_states} episodes per checkpoint. Manifest: {args.output}')


def evaluate(args):
    import os
    # Set the backend before importing robosuite/MuJoCo.
    os.environ.setdefault('MUJOCO_GL', args.render_backend)
    import random
    import tempfile
    os.environ.setdefault('NUMBA_CACHE_DIR', str(Path(tempfile.gettempdir())/f'hw1-numba-{os.getuid()}'))
    import torch
    import dill
    from utils.libero_rollouts import rollout

    manifest = json.loads(args.manifest.read_text())
    if manifest['protocol'] != 'hw1_matched_standard_states_v1':
        raise ValueError('Unknown evaluation protocol')
    if manifest.get('image_transform') != 'rotate_180':
        raise ValueError('Regenerate this manifest: the camera transform must match training (rotate_180)')
    output = args.output or args.checkpoint.parent/'matched_libero'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    print(f'Evaluation output (metrics and videos): {output.resolve()}', flush=True)
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    # Use the selected checkout and a run-local config; do not modify ~/.libero.
    import yaml
    args.libero_root = args.libero_root.resolve()
    sys.path.insert(0, str(args.libero_root))
    config_dir = output/'libero_config'
    config_dir.mkdir()
    base = args.libero_root/'libero/libero'
    paths = {'benchmark_root': str(base), 'assets': str(base/'assets'),
             'bddl_files': str(base/'bddl_files'), 'init_states': str(base/'init_files'),
             'datasets': str(base.parent/'datasets')}
    (config_dir/'config.yaml').write_text(yaml.safe_dump(paths))
    os.environ['LIBERO_CONFIG_PATH'] = str(config_dir.resolve())
    from libero.libero.envs import OffScreenRenderEnv
    # These are trusted local checkpoints: training stores full Python model objects.
    model = torch.load(args.checkpoint, map_location=args.device, pickle_module=dill, weights_only=False)
    cfg = model._cfg
    for key in ('to_name', 'split_seed', 'validation_fraction', 'buffer_size'):
        expected = manifest['dataset' if key == 'to_name' else key]
        if cfg.dataset[key] != expected:
            raise ValueError(f'Checkpoint dataset.{key} does not match manifest')
    cfg.device = args.device
    model.to(args.device).eval()
    tokenizer = text_model = None
    if cfg.dataset.encode_with_t5:
        from transformers import T5Tokenizer, T5ForConditionalGeneration
        tokenizer = T5Tokenizer.from_pretrained(cfg.dataset.t5_version)
        text_model = T5ForConditionalGeneration.from_pretrained(cfg.dataset.t5_version).eval()
    tasks = manifest['tasks']
    if args.task_index is not None:
        tasks = [tasks[args.task_index]]
    if args.smoke_steps is not None:
        tasks = [dict(tasks[0], init_state_ids=tasks[0]['init_state_ids'][:1])]
    smoke = args.task_index is not None or args.smoke_steps is not None
    records = []
    metadata = {'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': digest(args.checkpoint),
                'manifest_sha256': digest(args.manifest), 'device': args.device,
                'model_source_sha256': digest(HW1/'grp_model.py'),
                'rollout_source_sha256': digest(Path(__file__).with_name('libero_rollouts.py')),
                'evaluator_source_sha256': digest(__file__),
                'torch_version': torch.__version__,
                'smoke_test': smoke, 'argv': sys.argv}
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    bddl_root = args.libero_root/'libero/libero/bddl_files'
    init_root = args.libero_root/'libero/libero/init_files'
    with (output/'episodes.jsonl').open('w') as stream:
        for task in tasks:
            bddl, init = bddl_root/task['bddl_file'], init_root/task['init_file']
            if digest(bddl) != task['bddl_sha256'] or digest(init) != task['init_sha256']:
                raise ValueError('LIBERO task/state files differ from prepared manifest')
            states = torch.load(init, weights_only=False)
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
            try:
                for state_id in task['init_state_ids']:
                    random.seed(manifest['seed']+state_id)
                    np.random.seed(manifest['seed']+state_id)
                    torch.manual_seed(manifest['seed']+state_id)
                    env.seed(manifest['seed']+state_id)
                    stats, frames = rollout(model, env, states[state_id], task['instruction'],
                                            horizon=args.smoke_steps or manifest['horizon'], tokenizer=tokenizer,
                                            text_model=text_model, record_video=args.video)
                    row = dict(stats, task=task['bddl_file'], init_state_id=state_id)
                    records.append(row)
                    stream.write(json.dumps(row)+'\n'); stream.flush()
                    print(row, flush=True)
                    if frames:
                        import imageio
                        video_path = output/f'{bddl.stem}_init{state_id}.mp4'
                        imageio.mimsave(video_path, frames, fps=20)
                        print(f'Video saved: {video_path.resolve()}', flush=True)
            finally:
                env.close()
    per_task = []
    for task in tasks:
        rows = [r for r in records if r['task'] == task['bddl_file']]
        per_task.append({'task': task['bddl_file'], 'episodes': len(rows),
                         'success_rate': float(np.mean([r['success'] for r in rows])),
                         'mean_return': float(np.mean([r['return'] for r in rows])),
                         'train_episodes': task['train_episodes']})
    summary = {'completed': True, 'smoke_test': smoke,
               'tasks': per_task, 'episodes': len(records),
               'macro_success_rate': float(np.mean([t['success_rate'] for t in per_task])),
               'training_episode_weighted_success_rate': float(np.average(
                   [t['success_rate'] for t in per_task], weights=[t['train_episodes'] for t in per_task]))}
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(f'Results saved to {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--libero-root', type=Path, default=HW1.parents[1]/'LIBERO-course')
        p.add_argument('--output', type=Path, required=name == 'prepare')
        if name == 'prepare':
            p.add_argument('--run-dir', type=Path, required=True)
            p.add_argument('--arrow-dir', type=Path)
            p.add_argument('--initial-states', type=int, default=3)
            p.add_argument('--task-count', type=int, default=3)
            p.add_argument('--selection-seed', type=int, default=1337)
            p.add_argument('--horizon', type=int, default=400)
        else:
            p.add_argument('--manifest', type=Path, required=True)
            p.add_argument('--checkpoint', type=Path, required=True)
            p.add_argument('--device', default='cuda')
            p.add_argument('--render-backend', choices=['egl', 'osmesa', 'glfw'], default='egl')
            p.add_argument('--task-index', type=int, help='Single-task smoke test; excluded from full-suite claims')
            p.add_argument('--smoke-steps', type=int, help='Run only the first reset/task for this many steps; not a benchmark result')
            p.add_argument('--video', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        if args.initial_states < 1 or args.horizon < 1:
            parser.error('Initial-state count and horizon must be positive')
        prepare(args)
    else:
        if args.smoke_steps is not None and args.smoke_steps < 1:
            parser.error('--smoke-steps must be positive')
        evaluate(args)


if __name__ == '__main__':
    main()
