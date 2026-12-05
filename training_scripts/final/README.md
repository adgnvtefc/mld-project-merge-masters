# final
Description: the submitted recipe, one standalone script from the provided files to --out in under 2 h
Owner: both
Status: script written; reproduces dev 2.888 on an A10G in 100 minutes; fresh-machine timing not done

The recipe must run without ./lab (staff run it directly), fix every seed, and carry over only settings
written into the script (at most 1 MB). Time it end to end on a fresh g5.xlarge with no network.

Chosen recipe (November 21, 2026): Pruned Expert Stacks + own rows + distillation, 1,600 steps, dev 2.8880
(`results/20261121-0736_routed_heal-all-rows8k-ffnlr03-kd05-1600_hz`). It is `training_scripts/routed/build.py`'s
model plus `training_scripts/routed/heal.py` with `--train all --rank 32 --top-rows 8192 --commit 224 --lr 1e-4
--warmup 200 --ffn-lr-mult 0.3 --kd 0.5 --steps 1600`. Measured 99 minutes on our A10G (build 2.2, training
96.9), which leaves about 20 minutes for setup on a fresh machine. See `results_summary.md`.

| File | What it is |
|---|---|
| `train.py` | the final recipe: builds the Stacks from the provided models, trains them, writes the solution directory. Its defaults are the recipe; only `--out` is required |
| `model_def.py` | the solution's `load_model` (a copy of `routed/routed_model_def.py`, code unchanged); `train.py` copies it into `--out` |

    # on a fresh g5.xlarge, in the course repository with models/ and pool/ downloaded
    python3 training_scripts/final/train.py --out runs/final
    python3 code/create_submission.py runs/final

Dependencies: torch 2.10.0, numpy, and the course's `code/gpt.py` and `code/create_submission.py`. Nothing from
`lib/` or the other `training_scripts/` folders, and no network. `--root` points at the course repository if the
script is moved out of it.

`train.py` is the code of `routed/build.py`, `routed/heal.py`, `pruning/prune_sweep.py`, `pruning/assemble_oracle.py`,
`merging/merging.py` and `lib/data.py`, gathered into one file and cut to the branches the recipe uses. It also checks the
course limits (parameters, active parameters, causality) with `create_submission.py`'s own functions before
training, and it compares the build's weights fingerprint with the recorded one (`c8125bbd2bbcc065`).

Checks so far:

- **CPU, tiny models (November 30, 2026).** On fake two-layer models and fake pool files, `routed/heal.py` and `train.py`
  with the same settings gave the same build fingerprint, the same loss at every step, and bit-identical saved
  weights (130 tensors). The solution loads through `model_def.load_model`.
- **A10G, our instance (November 30, 2026), `results/20261130-1900_final_recipe_ay`.** Dev 2.8879 against 2.8880
  (difference -0.00002 [-0.00006, +0.00002]). Fingerprint `c8125bbd2bbcc065`. Whole script 100.1 minutes (build 2.2,
  training 97.7) with torch and the data already installed.
- **Not done yet:** a fresh g5.xlarge, timed including its setup.
