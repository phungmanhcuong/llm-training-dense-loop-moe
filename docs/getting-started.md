# Getting started

Everything on this page runs on a CPU. Full-size runs need a GPU; see [method](method.md).

## 1. Install

You need Python 3.10 or newer and PyTorch 2.2 or newer.

```bash
git clone https://github.com/phungmanhcuong/llm-training-dense-loop-moe
cd llm-training-dense-loop-moe
pip install torch pytest                               # add safetensors to score a release model
```

## 2. Build the training data

The repository ships the test split and the dataset settings. Build the training split once:

```bash
python3 src/make_dataset.py data/dataset_ladder_v2
```

This writes `data/dataset_ladder_v2/train.jsonl` (400,000 rows, about 20 MB). It builds all
three files again from a fixed seed and adds `train.jsonl` only if the shipped `test.jsonl`
and `meta.json` come out byte for byte the same. If they differ, nothing is changed.

## 3. See the task

```bash
python3 examples/quickstart/quickstart.py
```

It prints the first test chain, its answer and the size of one tiny model of each family.
The README shows [its output](../README.md#a-30-second-example).

## 4. Run the tests

```bash
python3 -m pytest
```

The full suite trains several tiny models, so it takes a few minutes on a laptop CPU.

## 5. Train a tiny model

This checks that everything runs. A model this small and this short stays at the guessing
level (about 0.8% at every chain length).

```bash
python3 src/train_loop.py --fresh --data data/dataset_ladder_v2 \
    --layers 2 --loops 2 --d 64 --dff 128 --heads 2 --pos rope \
    --steps 300 --batch 64 --every 100 --dev cpu --no-amp --no-compile --no-fused --no-bucket \
    --ckpt_dir runs/tiny --out runs/tiny.json
```

- `--loops 1` gives a dense model.
- For an MoE model use `src/train_moe.py` and add `--experts 4 --topk 2`:

```bash
python3 src/train_moe.py --fresh --data data/dataset_ladder_v2 \
    --layers 2 --experts 4 --topk 2 --d 64 --dff 128 --heads 2 --pos rope \
    --steps 300 --batch 64 --every 100 --dev cpu --no-amp --no-compile --no-fused --no-bucket \
    --ckpt_dir runs/tiny-moe --out runs/tiny-moe.json
```

- Use `--dev cpu --no-amp --no-compile --no-fused` on a computer without a GPU.

Every 100 steps it prints one line: the step, the loss, the accuracy at each chain length and
L\*. It writes `runs/tiny.json` (the history) and checkpoints in `runs/tiny/`; the
[reference](reference.md#files-a-run-writes) lists them.

## 6. Score the model

```bash
python3 src/score_model.py runs/tiny/ckpt_final.pt
```

This rebuilds the model from the settings saved in the checkpoint and tests it on all 9,000
test rows. A release model is scored the same way; the README shows how
([trained models](../README.md#trained-models)).

## 7. Continue after a crash

A run that stops before its last step can continue from its last checkpoint. Here
`--interrupt_after 200` plays the crash: the run tests, saves and exits with code 75.

```bash
TINY="--data data/dataset_ladder_v2 --layers 2 --loops 2 --d 64 --dff 128 --heads 2 --pos rope \
    --steps 300 --batch 64 --every 100 --dev cpu --no-amp --no-compile --no-fused --no-bucket \
    --ckpt_dir runs/crash --out runs/crash.json"
python3 src/train_loop.py --fresh $TINY --interrupt_after 200      # exits with code 75
python3 src/train_loop.py --resume runs/crash/ckpt_latest.pt $TINY   # steps 201 to 300
```

`--resume` needs the same settings. It refuses to continue if the code, the data, a setting
that shapes the run or the machine's software changed; `--allow_environment_change` accepts
a new machine and records it.

## 8. Change a running job

A running trainer reads `<ckpt_dir>/control.json` at each test step. To lower the learning
rate, end the run at a different step, or stop it:

```bash
python3 src/live_control.py runs/tiny/control.json '{"lr": 0.0001}'
python3 src/live_control.py runs/tiny/control.json '{"max_steps": 600}'
python3 src/live_control.py runs/tiny/control.json '{"stop": true}'
```

Each change is recorded in the history. Details: [reference](reference.md#srclive_controlpy).

## Next

- [Method](method.md): the task, the three families and the commands of the full-size runs.
- [Reference](reference.md): every option and the files a run writes.
- [Results](results.md): what the study found.
