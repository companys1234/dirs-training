# DIRS Training
Experimental PyTorch library for progressive depth training, residual energy regularization and reproducible time-to-quality (TTQ) comparisons.
DIRS combines an active prefix of residual blocks, identity-preserving growth (copy the last active block and zero the new residual output projections), and optional activation energy regularization. It is not a new optimizer. Speedup is workload-dependent; no universal speedup is promised. This release is a research prototype, not a reproduction of every prior experiment.
## Install
 `pip install git+https://github.com/companys1234/dirs-training.git` 

## example
```python

import os
import gc
import math
import time
import random
import torch

from tqdm.auto import tqdm
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset

from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
)

from dirs import DIRS, Schedule, Tracker
MODEL = "EleutherAI/pythia-70m"
DATASET = "roneneldan/TinyStories"

DEVICE = "cuda"

STEPS = 1000
BATCH_SIZE = 4
SEQ_LEN = 128

LR = 1.5e-4
NORM_WEIGHT = 0.005
MAX_GRAD_NORM = 1.0

EVAL_EVERY = 50
EVAL_BATCHES = 32

SEED = 42


USE_AMP = False

OUTPUT_DIR = "runs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

assert torch.cuda.is_available(), "CUDA GPU required"

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

gc.collect()
torch.cuda.empty_cache()
print("DIRS Training")


print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Steps:", STEPS)
print("Learning rate:", LR)
print("Norm weight:", NORM_WEIGHT)
print("Mixed precision:", USE_AMP)



tokenizer = AutoTokenizer.from_pretrained(MODEL)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
def prepare_dataset(split, num_tokens):

    dataset = load_dataset(
        DATASET,
        split=split,
        streaming=True,
    )

    tokens = []

    with tqdm(
        total=num_tokens,
        desc=f"Tokenizing {split}",
        unit="tok",
    ) as progress:

        for example in dataset:

            text = example["text"]

            ids = tokenizer.encode(
                text,
                add_special_tokens=False,
            )

            ids.append(tokenizer.eos_token_id)

            remaining = num_tokens - len(tokens)

            ids = ids[:remaining]

            tokens.extend(ids)

            progress.update(len(ids))

            if len(tokens) >= num_tokens:
                break

    if len(tokens) < num_tokens:
        raise RuntimeError(
            f"Not enough tokens in {split}: "
            f"{len(tokens)} / {num_tokens}"
        )

    tokens = torch.tensor(
        tokens,
        dtype=torch.long,
    )

    tokens = tokens.reshape(-1, SEQ_LEN)

    return TensorDataset(tokens)


train_dataset = prepare_dataset(
    "train",
    STEPS * BATCH_SIZE * SEQ_LEN,
)

val_dataset = prepare_dataset(
    "validation",
    EVAL_BATCHES * BATCH_SIZE * SEQ_LEN,
)
def collate_fn(examples):

    input_ids = torch.stack(
        [example[0] for example in examples]
    )

    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": input_ids.clone(),
    }


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    pin_memory=True,
    drop_last=True,
    num_workers=0,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    pin_memory=True,
    drop_last=True,
    num_workers=0,
)

print("\nTraining batches:", len(train_loader))
print("Validation batches:", len(val_loader))
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

config = AutoConfig.from_pretrained(MODEL)

config.use_cache = False

model = AutoModelForCausalLM.from_config(config)

model = model.to(
    device=DEVICE,
    dtype=torch.float32,
)

FULL_DEPTH = config.num_hidden_layers

PARAMETERS = sum(
    p.numel()
    for p in model.parameters()
)

assert all(
    p.dtype == torch.float32
    for p in model.parameters()
    if p.requires_grad
), "Model parameters must be FP32"

print("\nParameters:", f"{PARAMETERS:,}")
print("Full depth:", FULL_DEPTH)

schedule = Schedule.progressive(
    depth=FULL_DEPTH,
    steps=STEPS,
)

controller = DIRS(
    model,
    schedule,
    growth="copy",
    norm_weight=NORM_WEIGHT,
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01,
)

print("Initial active depth:", controller.depth)
USE_BF16 = (
    USE_AMP
    and torch.cuda.is_bf16_supported()
)

AMP_DTYPE = (
    torch.bfloat16
    if USE_BF16
    else torch.float16
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP and not USE_BF16,
    init_scale=128.0,
    growth_interval=2000,
)

def check_parameters():

    with torch.no_grad():

        for name, parameter in model.named_parameters():

            if not torch.isfinite(parameter).all().item():

                raise RuntimeError(
                    f"Non-finite model parameter: {name}"
                )


def check_loss(value, name, step):

    if not torch.isfinite(value).all().item():

        raise RuntimeError(
            f"Non-finite {name} at step {step}: "
            f"{value.detach().float().item()}"
        )


def move_batch(batch):

    return {
        key: value.to(
            DEVICE,
            non_blocking=True,
        )
        for key, value in batch.items()
    }

@torch.no_grad()
def validate(controller):

    was_training = model.training

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    try:

        for batch_index, batch in enumerate(val_loader):

            batch = move_batch(batch)

            # Always evaluate in FP32.
            with torch.autocast(
                device_type="cuda",
                enabled=False,
            ):

                out, _ = controller.forward(
                    **batch,
                    token_mask=batch["attention_mask"],
                    regularize=False,
                )

            loss = out.loss.float().item()

            if not math.isfinite(loss):

                raise RuntimeError(
                    "Non-finite validation loss: "
                    f"batch={batch_index}, "
                    f"depth={controller.depth}, "
                    f"loss={loss}"
                )

            num_tokens = (
                batch["labels"][:, 1:] != -100
            ).sum().item()

            total_loss += loss * num_tokens
            total_tokens += num_tokens

    finally:

        model.train(was_training)

    if total_tokens == 0:
        raise RuntimeError("Empty validation dataset")

    result = total_loss / total_tokens

    if not math.isfinite(result):
        raise RuntimeError(
            f"Invalid validation loss: {result}"
        )

    return result


controller.advance(0, optimizer)

check_parameters()

initial_loss = validate(controller)

print("\nInitial validation loss:", initial_loss)
print("Initial perplexity:", math.exp(initial_loss))

if not math.isfinite(initial_loss):

    raise RuntimeError(
        "Model is unstable before training"
    )

tracker = Tracker(DEVICE)
torch.cuda.reset_peak_memory_stats()
model.train()

tracker.begin()

tracker.record(
    0,
    controller.depth,
    initial_loss,
    tokens=0,
)

tracker.save(
    f"{OUTPUT_DIR}/dirs.csv"
)
skipped_updates = 0
successful_updates = 0
processed_tokens = 0
completed_steps = 0

last_depth = controller.depth

train_seconds = 0.0
validation_seconds = 0.0
progress = tqdm(
    enumerate(train_loader),
    total=STEPS,
    desc="DIRS Training",
    unit="step",
)

try:

    for step, batch in progress:

        if step >= STEPS:
            break

        torch.cuda.synchronize()

        step_start = time.perf_counter()
        controller.advance(
            step,
            optimizer,
        )

        if controller.depth != last_depth:

            tqdm.write(
                f"Growth at step {step}: "
                f"{last_depth} -> {controller.depth}"
            )

            check_parameters()

            last_depth = controller.depth

        optimizer.zero_grad(set_to_none=True)

        batch = move_batch(batch)
        with torch.autocast(
            device_type="cuda",
            dtype=AMP_DTYPE,
            enabled=USE_AMP,
        ):

            out, aux = controller.forward(
                **batch,
                token_mask=batch["attention_mask"],
            )

            ce_loss = out.loss.float()
            aux_loss = aux.float()

            loss = ce_loss + aux_loss
        check_loss(
            ce_loss,
            "cross-entropy loss",
            step + 1,
        )

        check_loss(
            aux_loss,
            "DIRS auxiliary loss",
            step + 1,
        )

        check_loss(
            loss,
            "total loss",
            step + 1,
        )
        previous_scale = scaler.get_scale()

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=MAX_GRAD_NORM,
            error_if_nonfinite=not scaler.is_enabled(),
        )

        if (
            not torch.isfinite(grad_norm).item()
            and not scaler.is_enabled()
        ):

            raise RuntimeError(
                f"Non-finite gradients at step {step + 1}"
            )
        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() < previous_scale:

            skipped_updates += 1

            tqdm.write(
                f"Skipped optimizer update "
                f"at step {step + 1}"
            )

        else:

            successful_updates += 1
        processed_tokens += (
            batch["labels"][:, 1:] != -100
        ).sum().item()

        completed_steps = step + 1

        torch.cuda.synchronize()

        train_seconds += (
            time.perf_counter() - step_start
        )
        progress.set_postfix(
            depth=f"{controller.depth}/{FULL_DEPTH}",
            loss=f"{ce_loss.item():.4f}",
            aux=f"{aux_loss.item():.4f}",
            grad=f"{grad_norm.item():.3f}",
            skipped=skipped_updates,
        )

        if (
            step == 0
            or (step + 1) % EVAL_EVERY == 0
            or step + 1 == STEPS
        ):

            check_parameters()

            torch.cuda.synchronize()

            eval_start = time.perf_counter()

            val_loss = validate(controller)

            torch.cuda.synchronize()

            validation_seconds += (
                time.perf_counter() - eval_start
            )

            if not math.isfinite(val_loss):

                raise RuntimeError(
                    f"Invalid validation loss "
                    f"at step {step + 1}: {val_loss}"
                )

            point = tracker.record(
                step + 1,
                controller.depth,
                val_loss,
                tokens=processed_tokens,
            )

            tracker.save(
                f"{OUTPUT_DIR}/dirs.csv"
            )

            perplexity = (
                math.exp(val_loss)
                if val_loss < 700
                else float("inf")
            )

            progress.set_postfix(
                depth=f"{controller.depth}/{FULL_DEPTH}",
                loss=f"{ce_loss.item():.4f}",
                aux=f"{aux_loss.item():.4f}",
                val=f"{val_loss:.4f}",
                ppl=f"{perplexity:.2f}",
                grad=f"{grad_norm.item():.3f}",
                time=f"{point.seconds:.1f}s",
                skipped=skipped_updates,
            )

            tqdm.write(
                f"Step {step + 1:4d} | "
                f"Depth {controller.depth}/{FULL_DEPTH} | "
                f"Train {ce_loss.item():.4f} | "
                f"Val {val_loss:.4f} | "
                f"PPL {perplexity:.2f} | "
                f"Time {point.seconds:.2f}s"
            )

except Exception as error:

    print("\nTraining interrupted:")
    print(type(error).__name__, str(error))

    tracker.save(
        f"{OUTPUT_DIR}/dirs_partial.csv"
    )

    raise

finally:

    progress.close()
assert completed_steps == STEPS, "Training incomplete"

assert controller.depth == FULL_DEPTH, (
    "Training ended before reaching full depth"
)

tracker.save(
    f"{OUTPUT_DIR}/dirs.csv"
)

final_point = tracker.points[-1]

final_loss = final_point.loss
final_ppl = math.exp(final_loss)
wall_seconds = final_point.seconds

peak_vram = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

print(f"Model:                 {MODEL}")
print(f"Parameters:            {PARAMETERS:,}")
print(f"Final depth:           {controller.depth}/{FULL_DEPTH}")
print(f"Training steps:        {completed_steps}")
print(f"Successful updates:    {successful_updates}")
print(f"Skipped updates:       {skipped_updates}")
print(f"Processed tokens:      {processed_tokens:,}")
print(f"Initial loss:          {initial_loss:.6f}")
print(f"Final validation loss: {final_loss:.6f}")
print(f"Final perplexity:      {final_ppl:.4f}")
print(f"Training time:         {train_seconds:.2f}s")
print(f"Validation time:       {validation_seconds:.2f}s")
print(f"Wall-clock time:       {wall_seconds:.2f}s")
print(f"Peak VRAM:             {peak_vram:.2f} GB")
print(f"Training curve:        {OUTPUT_DIR}/dirs.csv")


import json

results = {
    "model": MODEL,
    "dataset": DATASET,
    "method": "DIRS",
    "parameters": PARAMETERS,
    "seed": SEED,
    "steps": completed_steps,
    "batch_size": BATCH_SIZE,
    "sequence_length": SEQ_LEN,
    "learning_rate": LR,
    "norm_weight": NORM_WEIGHT,
    "mixed_precision": USE_AMP,
    "full_depth": FULL_DEPTH,
    "final_depth": controller.depth,
    "initial_loss": initial_loss,
    "validation_loss": final_loss,
    "validation_perplexity": final_ppl,
    "train_seconds": train_seconds,
    "validation_seconds": validation_seconds,
    "wall_seconds": wall_seconds,
    "processed_tokens": processed_tokens,
    "successful_updates": successful_updates,
    "skipped_updates": skipped_updates,
    "peak_vram_gb": peak_vram,
    "gpu": torch.cuda.get_device_name(0),
}

with open(
    f"{OUTPUT_DIR}/dirs_results.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        results,
        file,
        indent=4,
        allow_nan=False,
    )
```
## Compatibility and limitations
- Single-process eager PyTorch; CPU tests on custom residual networks. Experimental GPT-NeoX/Pythia and GPT-2 adapters for causal LM wrappers; actual HF and CUDA integration not yet validated in this release. No arbitrary-architecture guarantee.
- Full model stays allocated; inactive blocks do not execute in the controller forward. Optimizer must be constructed on all parameters. Existing optimizer state is preserved; newly activated blocks have their optimizer state cleared. No memory savings guarantee.
- Temporary ModuleList replacement is not thread-safe. No DDP/FSDP, torch.compile, gradient checkpointing,KV cache, quantized or sharded models. Do not use direct model forward for partial-depth evaluation.
- Save full model and optimizer state plus controller state (`torch.save`); restore all three before resuming.Save RNG, sampler, scaler and scheduler states yourself. The tracker does not resume a clock across sessions. Call `advance` once per optimizer update, not per microbatch. Do not grow between accumulation microbatches.
- Norm weight and schedule require tuning; rank suppression is a research hypothesis, not a causal guarantee.
