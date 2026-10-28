# HW1 experiments

Run commands from the repository root with `roble` activated. No training is
started by creating these configurations. All profiles share the same data and
episode split seed. These profiles use the cached multi-episode dataset
`gberseth/libero-data-no-noops-64px` (28,656 rows, 199 terminal markers), rather
than the single-episode debug dataset `gberseth/libero_spatial_0`. The loader
accepts its existing seven-component pose layout. Normalization statistics are
recomputed using training episodes only. The common baseline uses 256-dimensional embeddings, one
observation, one action, continuous targets, and random goal-modality masking.

| Profile (`+experiment=...`) | Run name | Difference from baseline |
| --- | --- | --- |
| `continuous` | `q1_continuous` | Continuous baseline |
| `discrete` | `q1_discrete` | 14-bin classification |
| `encoding128` | `q2_encoding128` | Embedding width 128 |
| `encoding256` | `q2_encoding256` | Embedding width 256 |
| `character512` | `q3_character512` | Character encoding, embedding width 512 |
| `t5` | `q3_t5` | T5 text embeddings, embedding width 512 |
| `history2` | `q4_history2` | T5, width 512, two observations, one action |
| `chunk4` | `q5_chunk4` | T5, width 512, two observations, four actions |
| `chunk8` | `q5_chunk8` | T5, width 512, two observations, eight actions |

All profiles except `discrete` use continuous actions. Compare `t5` against
`character512` so that both models use the same width; the encoding-size
comparison remains `encoding128` versus `encoding256`. Later sections are
configured cumulatively: `history2` inherits `t5`, and `chunk4`/`chunk8` inherit
`history2`. Compare `t5` versus `history2` for history length, then `history2`
(chunk size 1) versus `chunk4` and `chunk8` for action chunking. Each comparison
therefore keeps text encoding and model width fixed. The two-frame projection
now passes forward/backward checks; full T5 training has not been verified.
Simulation remains opt-in because
the existing simulator paths need the other repairs identified in that review.

## One experiment

```bash
python hw1/mini_grp.py +experiment=continuous
```

Hydra overrides still work, for example `batch_size=8` or `r_seed=42`.
`dataset.split_seed=1337` stays fixed independently of the training seed, so
comparisons use the same held-out episodes. Keep dataset selection and buffer
size identical when comparing experiments.

Each process gets a separate W&B run and saves its checkpoint, model source,
Hydra configuration, and training log in:

```text
data/<experiment.name>/<timestamp-with-microseconds>/
```

The timestamp avoids overwriting earlier runs. Existing W&B logging is online
unless you explicitly set `WANDB_MODE=offline` in your terminal.

## Evaluation metrics and checkpoints

At iteration zero, every `eval_interval`, and after the final training iteration,
each run writes the same record to `metrics.jsonl` and W&B (unless `testing=true`).
Local JSONL logging remains enabled in testing mode. Metric fields are:

| Field | Meaning |
| --- | --- |
| `iteration` | Number of completed training minibatches |
| `optimizer_step` | Completed parameter updates (accounts for gradient accumulation) |
| `elapsed_seconds` | Wall time since the training loop started, including evaluation and saving |
| `learning_rate` | Current optimizer learning rate |
| `train loss`, `val loss` | Native MSE or cross-entropy on fixed evaluation-mode samples |
| `train/action_mse`, `val/action_mse` | Decoded prediction error against original actions, averaged over valid components |
| `train/first_action_mse`, `val/first_action_mse` | Decoded MSE for only the first action of each chunk |
| `memory`, `buffer_size` | Existing memory diagnostics in MB |

Decoded metrics compare against raw demonstrated actions, not the bin centers
used for discrete labels. Masks exclude targets after termination. Losses and
errors are weighted by the number of valid components across evaluation batches.
The all-action metric covers the model's full chunk; the first-action metric
compares the same prediction horizon for chunk sizes 1, 4, and 8.

Evaluation batches are sampled once and frozen on CPU before training. They are
not affected by later buffer refreshes. Evaluation disables input noise,
augmentation, dropout, gradients, and random modality masking. It restores the
model's previous training/evaluation mode and does not advance training sampling
RNGs. Changing training batch size does not change evaluation batch size.

The defaults use `evaluation.seed=1337`, `evaluation.batch_size=32`, and
`eval_iters=5`. Every profile selects from the same population with room for
`evaluation.reference_obs_stacking=2` and
`evaluation.reference_action_stacking=8`. Keep these values, the split seed,
dataset, and buffer size fixed across comparisons. Models exceeding those
reference limits raise an error; increase the limits for all compared runs.

`evaluation_samples.json` records the dataset, evaluation settings, starting
rows, episode IDs, and insertion IDs for each frozen batch. `effective_config.yaml`
saves the configuration after training-only normalization statistics have been
computed, and W&B's configuration is updated to match.

Checkpoints are preserved at zero, each `checkpoint_interval` (default 1000), and
the final iteration:

```text
checkpoints/step_000000.pth
checkpoints/step_001000.pth
...
miniGRP.pth                  # latest saved model, existing evaluation interface
```

These checkpoints contain the model, including its effective configuration, for
later simulator evaluation. `grp_model.py` is copied alongside them in the run
root. Simulator success-rate computation remains separate. No plotting script is
added; the JSONL records and W&B histories supply the values for report figures.

## Several experiments

Sequential execution (recommended on the laptop's single 4 GB GPU):

```bash
python hw1/run_experiments.py continuous discrete encoding128 encoding256 chunk4 chunk8
```

To run at most two experiments simultaneously, using separate Python processes:

```bash
python hw1/run_experiments.py continuous discrete --parallel 2 --override batch_size=4
```

This shares the same GPU; it does not divide or reserve GPU memory. Both model
activations and dataset buffers occupy memory in each process. Reduce batch size
and/or buffer size consistently across the comparison if needed. Two processes
are not necessarily faster than sequential runs on a single GPU.

Console output is captured separately in `data/launch_logs/`. The launcher
prints each log path, waits for all selected runs, and exits nonzero if any run
fails. It continues other runs after a failure. Preview without launching:

```bash
python hw1/run_experiments.py continuous discrete --parallel 2 --dry-run
```

For multiple GPUs, launch separate terminal commands with different
`CUDA_VISIBLE_DEVICES` values before Python starts. Hydra's ordinary `--multirun`
uses its basic sequential launcher; it does not itself imply parallel execution.

## Episode-level validation

The buffer records a row's episode ID and insertion sequence number. Termination
flags end episodes. At first sampling, it deterministically shuffles episode IDs
using `dataset.split_seed`, reserves approximately `dataset.validation_fraction`
(default 20%) for validation, and assigns the rest to training. At least one
episode is reserved for each split. A partially loaded episode remains one group.

Membership stays fixed during that buffer's lifetime. Source episode keys passed
by the TFDS loader ensure repeated loads of the same episode keep their split.
New source episodes receive a seeded assignment. If only one split remains in a
small rolling buffer, sampling the absent split fails with an explanation rather
than falling back to the other split. Use enough buffer capacity for both groups.

Observation history stays inside the sampled episode. Chunks may read subsequent
episodes into padded slots, but those targets are masked from the loss. Chunks
and histories never cross the physical write discontinuity after circular-buffer
wraparound. Cached eligible indices are invalidated after insertion. A lock
prevents insertion while a batch is being constructed. If normalization statistics
are recomputed, only training rows are used.

The buffer needs at least two episodes. If a small dataset contains only one,
increase the loaded data or choose a multi-episode dataset; splitting that one
episode's timesteps would leak overlapping trajectory data into validation.

## Two-frame patch layout

For 8x8 patches, one RGB frame supplies `8 * 8 * 3 = 192` values per patch.
The tokenizer makes two separate 192-value tokens when using two frames.
Both patch projections now accept 192 values, so the token widths match.
Goal images stay single-frame.

Training and simulator history ordering must agree as well; simulator rollout
validation is separate from the model's forward/backward shape checks.

## Optional matched-task LIBERO evaluation

`evaluate_matched_libero.py` prepares a manifest without materializing dataset
images. It reconstructs the original seeded episode-group split and checks it
against the run's saved `evaluation_samples.json`. Only instructions exposed in
training and matching exactly one local BDDL task are included. Ambiguous scenes,
missing exact matches, and validation-only instructions are recorded as excluded.
This is a supported subset of training instructions, not a reconstruction of the
original scene distribution. The dataset's terminal-based episode groups sometimes
contain more than one instruction; frequency weights count groups containing an
instruction, not independently verified source trajectories.

The prepared manifest at `data/hw1/matched_libero_manifest.json`
contains 50 tasks, the first five bundled `.init` states per task, and a 400-action
horizon (250 episodes/checkpoint). Task and state file hashes are pinned. Standard
initial states are not recovered demonstration states, and we cannot establish
whether they overlap with the source demonstrations. Do not describe this as
strictly held-out starting configurations. All rollouts use text-only conditioning;
these do not measure goal-image performance. Neither scene provenance nor camera
and pose conventions can be proven from instruction matching alone.

Recreate the manifest from a saved reference run, if needed:

```bash
python hw1/utils/evaluate_matched_libero.py prepare \
  --run-dir data/hw1/q3_t5/2026-10-29_00-02-54-429257 \
  --output data/hw1/matched_libero_manifest.json
```

Use `--arrow-dir PATH` if multiple dataset revisions are cached. It must point to
an Arrow-shard directory containing `dataset_info.json`. Use `--libero-root PATH`
with the individual evaluator to select another LIBERO checkout; the default is
the sibling `../LIBERO-course` checkout. The evaluator creates its own run-local LIBERO
configuration and leaves `~/.libero/config.yaml` unchanged.

Preview checkpoint selection, then perform short simulator checks:

```bash
python hw1/utils/run_matched_libero.py \
  --manifest data/hw1/matched_libero_manifest.json --dry-run

python hw1/utils/run_matched_libero.py \
  --manifest data/hw1/matched_libero_manifest.json --smoke-steps 2
```

Launch the full nine-model evaluation sequentially on the GPU:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python hw1/utils/run_matched_libero.py \
  --manifest data/hw1/matched_libero_manifest.json
```

Run inside tmux on a remote host. This launcher does not prevent system sleep.
By default it searches `data/hw1/` and `data/` for the latest trained run per configuration.
Use `--run-root` to select one directory. It requires a saved checkpoint
at the same training step (default 10,000), and stops the queue on any error.
Iteration-zero attempts are excluded. `--names q1_continuous q1_discrete` evaluates
only that comparison. Add `--device cpu` for CPU inference. A GPU still needs a
working headless rendering backend; the default is EGL.

Each evaluation creates a distinct directory under
`data/hw1/matched_libero_results/<name>/` with:

- `manifest.json`: task definitions, initial state IDs, and evaluation protocol.
- `metadata.json`: checkpoint hash, manifest hash, invocation, and smoke-test flag.
- `libero_config/config.yaml`: run-local simulator asset paths.
- `episodes.jsonl`: success, return, and action count, flushed after each episode.
- `summary.json`: per-task results, equal-task mean success, and success weighted
  by training episode-group frequency over the included subset.

These are local files; this evaluator does not upload to W&B. A crashed run keeps
partial episode records and does not receive a completed summary. Smoke tests are
explicitly marked and must not be used as benchmark results. To save rollout
videos, call the individual evaluator with `--video`, a checkpoint and manifest;
`--task-index N` restricts it to one task and marks the result as a smoke test.

Rollouts restore the initial state after one reset and use its returned
observations. The old `sim_eval.DictWrapper.reset(options={"init_state": ...})`
path now does the same, avoiding a second reset after restoration. The matched
rollout path does not require Gymnasium's version-specific frame-stack wrapper.
It packs history oldest-first with the training buffer's `(color, time)` channel
ordering, updates history after every action within a chunk, truncates/pads T5 to
the training token length, uses axis-angle robot orientation, and converts dataset
gripper openness `g` to LIBERO's command `1 - 2 * clip(g, 0, 1)`. Other action
components retain their decoded scale. Previous actions stay in dataset units.
Images rotate by 180 degrees (both axes flipped), matching the cached training images. It restores the
model's original train/eval mode and stops chunks at the action horizon or success.

### Reduced evaluation: three tasks, three configurations, with videos

The current recommended manifest is
`data/hw1/matched_libero_3tasks_3states.json`.
Preparation now defaults to three tasks sampled without replacement from the
50 eligible instruction matches using `--selection-seed 1337`, then stores them
in a fixed order. Every model uses the same three tasks and the first three
bundled states (IDs 0, 1, 2). This is 9 episodes/model and 81 for all nine models;
report it as a small task subset, not performance across all 50 eligible tasks.
The earlier 50-task manifest is preserved separately.

```bash
python hw1/utils/evaluate_matched_libero.py prepare \
  --run-dir data/hw1/q3_t5/2026-10-29_00-02-54-429257 \
  --task-count 3 --initial-states 3 \
  --output data/hw1/matched_libero_3tasks_3states.json

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python hw1/utils/run_matched_libero.py \
  --manifest data/hw1/matched_libero_3tasks_3states.json \
  --video
```

The launcher forwards `--video` to each evaluator. MP4 files are saved alongside
`episodes.jsonl` in
`data/hw1/matched_libero_results/<model>/<timestamp>/`.
The evaluator prints the absolute output directory at startup and each video
path after saving it. Videos appear after each episode finishes, not during it.

When running the individual evaluator without `--output`, its default remains
`<checkpoint-parent>/matched_libero/<timestamp>/`. Thus a checkpoint in the
chunk-8 run root saves videos under that run's `matched_libero` folder, rather
than under the launcher's `matched_libero_results` folder.
To recreate the original full manifest with current defaults, explicitly pass
`--task-count 50 --initial-states 5` during preparation.

### Camera-orientation correction

The first evaluation videos used a vertical-only flip, leaving the scene
horizontally mirrored relative to the cached demonstrations (cabinet and book
positions were visibly reversed). Those rollouts are not valid evidence of
policy performance under matching input conventions. The evaluator now flips
both axes, and manifests record `image_transform: rotate_180`. Older manifests
are rejected until regenerated. Existing result directories are preserved with
their original manifest and source hashes; do not mix them with corrected runs.
