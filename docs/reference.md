# Reference

Every command, every option and every environment variable, and the files a run writes.
`tests/test_docs.py` fails when an option is missing here or its default is wrong.

## Commands

| Command | What it does |
|---|---|
| `python3 src/make_dataset.py [FOLDER]` | Builds the dataset in `FOLDER` (default `data/dataset_ladder_v2`). If the folder already holds the shipped `test.jsonl` and `meta.json`, it adds `train.jsonl` only when a fresh build gives the same bytes for both |
| `python3 src/train_loop.py OPTIONS` | Trains a dense (`--loops 1`) or looped (`--loops K`) model |
| `python3 src/train_moe.py OPTIONS` | Trains a mixture-of-experts model |
| `python3 src/score_model.py MODEL` | Scores a checkpoint or a release folder on all 9,000 test rows, on the CPU |
| `python3 scripts/export_release.py CHECKPOINT OUT --made-from TEXT` | Turns a checkpoint into a release folder |
| `python3 scripts/make_report.py` | Rebuilds `docs/results.md`, the README results table and the charts from `results/` |
| `python3 src/live_control.py PATH JSON` | Sends a change to a running trainer |

## Trainer options

`src/train_loop.py` and `src/train_moe.py` take the same options, plus a few of their own.
A switch written `--x`, `--no-x` is on or off; the default is in the second column.
Pass exactly one of `--fresh` and `--resume`.

### Both trainers

| Option | Default | What it does |
|---|---|---|
| `--fresh` | off | Start a new run. Refused if the checkpoint folder already holds `ckpt_*.pt` or `control.json*`, or if `--out` exists |
| `--resume` | none | Continue from this checkpoint. Refused if the code, the data or a setting that shapes the run changed since it was written |
| `--data` | `dataset_ladder_v2` | Dataset folder. Pass `data/dataset_ladder_v2` from the repository root |
| `--out` | `result.json` | JSON history: the settings, hashes and one row per test. Rewritten at every checkpoint |
| `--ckpt_dir` | `ckpt` | Folder for checkpoints and the `control.json` mailbox |
| `--dev` | `cuda` | Device. Use `cpu` with `--no-amp --no-compile --no-fused` |
| `--layers` | 8 | Number of different layers |
| `--loops` | 1 | Times the whole stack runs; depth is layers × loops |
| `--d` | 256 | Model width |
| `--dff` | 1024 | Width of the feed-forward layer and of each expert |
| `--heads` | 4 | Attention heads; must divide `--d`, and the head size must be even with `--pos rope` |
| `--pos` | `learned` | Positions: `learned` or `rope` (rotary) |
| `--steps` | 30000 | Training updates |
| `--batch` | 32 | Rows per update |
| `--lr` | 0.0003 | Peak learning rate, in (0, 0.01]. It stays constant after the warm-up |
| `--warmup` | 1000 | Steps of linear learning-rate warm-up |
| `--wd` | 0.1 | AdamW weight decay |
| `--clip` | 5.0 | Gradient-norm clipping; a non-finite norm stops the run |
| `--seed` | 1337 | Seed for the weights and the batch order |
| `--every` | 2000 | Test on all 9,000 test rows, and save `ckpt_latest.pt`, every this many steps. The last step is always tested |
| `--ckpt_every` | 10000 | Also keep `ckpt_<step>.pt` at a test step that is a multiple of this |
| `--limit` | 0 | Use only the first N training rows; 0 uses all |
| `--amp`, `--no-amp` | on | bfloat16 autocast |
| `--compile`, `--no-compile` | on | `torch.compile` the model for training |
| `--compile_mode` | `reduce-overhead` | The `torch.compile` mode |
| `--compile_scope` | `model` | `model` compiles one graph; `block` compiles each layer once |
| `--fused`, `--no-fused` | on | Fused AdamW; needs a CUDA device |
| `--bucket`, `--no-bucket` | on | Cut each batch after its longest chain, so padding is not computed |
| `--tf32` | off | Allow TF32 matrix products on the GPU |
| `--act_ckpt`, `--no-act_ckpt` | off | Recompute each layer during the backward pass to save memory. Dense layers only |
| `--warm_from` | none | Start a fresh run from the weights of this finished checkpoint (not its optimizer) |
| `--warm_parent_sha256` | none | Expected SHA-256 of the `--warm_from` file; checked before it is loaded |
| `--warm_legacy_schema` | off | Accept a `--warm_from` checkpoint of an older schema, and record that |
| `--allow_environment_change` | off | Resume on a different machine or software version, and record the run as a migration |
| `--interrupt_after` | 0 | Test, save and exit with code 75 after this step (for crash tests); 0 is off |
| `--bench` | 0 | Time the steps up to this one, print ms per step and exit; nothing is tested or saved |
| `--bench_skip` | 0 | Steps left out of the `--bench` timing (compile and warm-up) |
| `--s3_uri` | none | Copy checkpoints to this S3 prefix with the `aws` command; `--resume` can fetch from it |
| `--s3_secs` | 1200 | Least seconds between two periodic S3 copies |
| `--legacy_resume` | off | Always refused: there is no safe migration of old checkpoints |

### Only `src/train_loop.py`

| Option | Default | What it does |
|---|---|---|
| `--loop_norm` | `inside` | `inside` applies the final LayerNorm after each pass; `end` once after the last pass |
| `--decay_norms`, `--no-decay_norms` | on | Decay every weight. `--no-decay_norms` leaves 1-D weights out, as `train_moe.py` does |
| `--init_depth` | 0 | Depth used to scale the initial residual output weights; 0 means layers × loops |
| `--damp` | off | Scale each layer's residual update by 1 / loops |
| `--damp_compensate` | off | Multiply the initial residual output weights by loops; needs `--damp` |
| `--cot` | off | Always refused: no chain-of-thought dataset ships with this repository |

### Only `src/train_moe.py`

| Option | Default | What it does |
|---|---|---|
| `--experts` | 1 | Experts per MoE layer; 1 gives a dense model |
| `--topk` | 2 | Experts the router picks for each token |
| `--moe_every` | 2 | Layer `i` (counted from 0) has experts when `i + 1 + moe_offset` is a multiple of this |
| `--moe_offset` | 0 | Shifts which layers have experts |
| `--aux_alpha` | 0.01 | Weight of the load-balancing loss |
| `--z_beta` | 0.001 | Weight of the router z-loss |
| `--dispatch` | `static` | `static` runs every expert on every token; `sparse_eager` only the picked ones (needs `--no-compile`) |

`train_moe.py` never decays 1-D weights or routers.

## Other options

### `src/score_model.py`

| Option | Default | What it does |
|---|---|---|
| `model` | (required) | A release folder (`config.json` and `model.safetensors`) or a trainer checkpoint |
| `--data` | `data/dataset_ladder_v2` | Dataset folder; needs `train.jsonl` too, so build it first |
| `--json` | none | Also write the scores to this file |

### `scripts/export_release.py`

| Option | Default | What it does |
|---|---|---|
| `checkpoint` | (required) | The trainer checkpoint to export |
| `out` | (required) | New folder to create; it must not exist |
| `--made-from` | (required) | One plain sentence on how the model was made |
| `--data` | `data/dataset_ladder_v2` | Dataset folder used to score the exported files |

### `scripts/make_report.py`

| Option | Default | What it does |
|---|---|---|
| `--check` | off | Change nothing; exit with an error if the page, the README table or both are out of date |

### `src/live_control.py`

| Option | Default | What it does |
|---|---|---|
| `path` | (required) | The run's mailbox: `<ckpt_dir>/control.json` |
| `json_payload` | (required) | A JSON object with any of `lr` (a number in (0, 0.01]), `max_steps` (a whole number above the current step) and `stop` (`true` or `false`) |

The trainer reads the mailbox at each test step, applies the change, records it in the history
and renames the file to `control.json.applied_<step>.<id>`, or `control.json.rejected.<id>` if
it is not valid. `live_control.py` also leaves `control.json.lock`, which keeps two senders
from writing at once. A run changed this way is not a "registered endpoint" and cannot be used with
`--warm_from`.

## Environment variables

| Variable | What it does |
|---|---|
| `CAMPAIGN_INSTANCE_ID` | Recorded in each run segment as the machine id; no effect on training |
| `CAMPAIGN_AVAILABILITY_ZONE` | Recorded in each run segment; no effect on training |
| `CAMPAIGN_AMI_ID` | Recorded in each run segment; no effect on training |
| `CUBLAS_WORKSPACE_CONFIG` | Read by PyTorch; recorded, and a change refuses `--resume` without `--allow_environment_change` |
| `CUDA_VISIBLE_DEVICES` | Read by PyTorch; recorded in the same way |
| `PYTHONHASHSEED` | Recorded in the same way |
| `TORCHINDUCTOR_CACHE_DIR` | Read by `torch.compile`; recorded in the same way |
| `TORCHINDUCTOR_FX_GRAPH_CACHE` | Read by `torch.compile`; recorded in the same way |
| `OMP_NUM_THREADS` | CPU threads; recorded in the same way |
| `MKL_NUM_THREADS` | CPU threads; recorded in the same way |

With `--s3_uri`, the `aws` command uses its usual credentials (environment, profile or
instance role). The trainer never reads or stores them.

## Files a run writes

| File | When |
|---|---|
| `<ckpt_dir>/ckpt_initial.pt` | At the start of a fresh run, before any update |
| `<ckpt_dir>/ckpt_latest.pt` | At the start of a fresh run, at every test step, and at the end |
| `<ckpt_dir>/ckpt_<step>.pt` | At a test step that is a multiple of `--ckpt_every` |
| `<ckpt_dir>/ckpt_final.pt` | At the end, also when the run was stopped early |
| `--out` | With every checkpoint: settings, dataset and source hashes, run segments and the test history |
| `<s3_uri>/<ckpt_dir name>/snapshot_<sha256>.pt`, `latest.json` | With `--s3_uri`: a copy of the checkpoint and a pointer to it |

Every file is written to a temporary name and then renamed, so a crash never leaves half a
file. Checkpoints are loaded with `torch.load(weights_only=True)`. Exit code 0 means done
(or `--bench` finished), 75 means `--interrupt_after` was reached.
