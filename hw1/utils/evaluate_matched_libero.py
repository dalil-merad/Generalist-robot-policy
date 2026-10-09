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
