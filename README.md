# DIRS Training

Experimental PyTorch library for progressive depth training, residual energy regularization and reproducible time-to-quality (TTQ) comparisons.

DIRS combines an active prefix of residual blocks, identity-preserving growth (copy the last active block and zero the new residual output projections), and optional activation energy regularization. It is not a new optimizer. Speedup is workload-dependent; no universal speedup is promised. This release is a research prototype, not a reproduction of every prior experiment.

## Install

```bash
pip install -e .
# Optional Hugging Face integration
pip install -e '.[hf]'
# Development
pip install -e '.[dev]'
```

After publishing, users can install with `pip install git+https://github.com/<OWNER>/dirs-training.git` (replace OWNER with the actual account).

## Hugging Face example (experimental adapter)

```python
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from dirs import DIRS, Schedule, Tracker

config = AutoConfig.from_pretrained('EleutherAI/pythia-70m')
config.use_cache = False
model = AutoModelForCausalLM.from_config(config).cuda()
steps = 1000
schedule = Schedule.progressive(config.num_hidden_layers, steps)
controller = DIRS(model, schedule, growth='copy', norm_weight=0.005)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
tracker = Tracker('cuda')
tracker.begin()
# Supply your own train_loader and validation function.
for step, batch in enumerate(train_loader):
    if step >= steps: break
    controller.advance(step, optimizer)
    optimizer.zero_grad(set_to_none=True)
    batch = {k: v.cuda() for k, v in batch.items()}
    out, aux = controller.forward(**batch, token_mask=batch.get('attention_mask'))
    (out.loss + aux).backward()
    optimizer.step()
    if (step + 1) % 50 == 0 or step + 1 == steps:
        # validate must use controller.forward(..., regularize=False),
        # model.eval(), torch.no_grad(), and restore model.train().
        val_loss = validate(controller)
        tracker.record(step + 1, controller.depth, val_loss)
        tracker.save('runs/dirs.csv')
```

The snippet is an integration template; `train_loader` and `validate` are supplied by the user. For baseline use `Schedule(((0, config.num_hidden_layers),))` and `norm_weight=0`. For fixed growth without norm use the progressive schedule and `norm_weight=0`. Custom schedules use zero-based optimizer-step boundaries, e.g. `Schedule(((0,3),(550,6),(800,12)))`. For custom residual models specify `layer_path='layers'` and `projections=('out',)` (paths relative to each block). Only use projections whose zeroing makes the block an identity. Verify logits before/after growth in eval mode on your model.

## Runnable smoke benchmark

```bash
python examples/benchmark.py --device cpu --steps 100 --target 0.5
# or --device cuda
```

Synthetic regression, identical initialization and batches per arm. This tests the integration, not language-model performance. It writes separate CSVs for AdamW, Copy Growth and DIRS.

## TTQ and timing

```bash
dirs runs/adam.csv runs/dirs.csv --target 0.5 --full-depth 8 --stable 1
```

The CSV columns are `step,depth,loss,seconds,tokens`. `Tracker` measures synchronized elapsed wall time from `begin()`, including growth, validation, controller and other work inside the interval. Setup before `begin()` is excluded. `tokens` is optional cumulative work (pass actual token count for LMs). TTQ uses the first observed evaluation at full depth satisfying a fixed target; `--stable 3` reports the time of the third consecutive qualifying observation. No interpolation. `--direction max` supports accuracy-like metrics in the loss column. Unreached targets are censored (JSON null), never counted as zero or infinite speedup. Speedup = baseline TTQ / candidate TTQ. Use independent pilot data to choose targets, identical evaluation cadence, hardware, precision, seeds, and validation examples; compare both fixed growth and full-depth baselines. Report final held-out quality and multiple seeds separately. CSV persistence overhead is included in subsequent observations. Do not mix training-only time with wall time.

## Compatibility and limitations

- Single-process eager PyTorch; CPU tests on custom residual networks. Experimental GPT-NeoX/Pythia and GPT-2 adapters for causal LM wrappers; actual HF and CUDA integration not yet validated in this release. No arbitrary-architecture guarantee.
- Full model stays allocated; inactive blocks do not execute in the controller forward. Optimizer must be constructed on all parameters. Existing optimizer state is preserved; newly activated blocks have their optimizer state cleared. No memory savings guarantee.
- Temporary ModuleList replacement is not thread-safe. No DDP/FSDP, torch.compile, gradient checkpointing, KV cache, quantized or sharded models. Do not use direct model forward for partial-depth evaluation.
- Save full model and optimizer state plus controller state (`torch.save`); restore all three before resuming. Save RNG, sampler, scaler and scheduler states yourself. The tracker does not resume a clock across sessions. Call `advance` once per optimizer update, not per microbatch. Do not grow between accumulation microbatches.
- Norm weight and schedule require tuning; rank suppression is a research hypothesis, not a causal guarantee. FHDU and adaptive layer freezing are intentionally excluded.

## Development

```bash
pytest -q
```

License: not yet selected. Repository owner should choose a license before public distribution. No claim of publication or peer review.

## Optional Pythia/WikiText-2 benchmark

```bash
pip install -e '.[hf]'
python examples/pythia_wikitext.py --device cuda --steps 600 --target 7.0
```

This script uses random initialization, paired training windows, fixed validation windows and held-out test loss. It uses FP32 AdamW, not the mixed-precision/8-bit optimizer of the earlier large-model experiments. The example target 7.0 is illustrative; preselect a reachable target from an independent pilot. GPU memory and runtime depend on model size. This example has been syntax-checked only; Hugging Face is not installed in the development environment.
