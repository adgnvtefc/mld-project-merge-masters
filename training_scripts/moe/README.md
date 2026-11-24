# moe
Description: one model with shared embeddings and attention and the four experts' MLPs, each token routed to one expert (top-1) by a causal prefix router
Owner: ay
Status: active

`moe_model.py` holds the model, the builder from the provided checkpoints, the closed-form router and
embedding-map fits, and save/load. It is also every MoE solution's `model_def.py`. Budget: ~295M total and
~124M active (one expert MLP per token), or ~297M total with the embedding maps.

| Script | Variant | What it does |
|---|---|---|
| `init_check.py` | `init-check` | no training: for each source of the shared parts, with and without embedding maps, scores the MoE on pool-val with perfect routing and with the prefix router; saves the best as a solution (scored on dev) |
| `heal.py` | `heal-all` | train the starting MoE (mean5 + maps) with the next-token loss, every weight trained, routed by the domain label; router refitted before scoring and saving |
| `heal.py --train shared` | `heal-shared` | the same with the experts' MLPs frozen: only embeddings, attention, LayerNorms and maps train |
| `heal.py --expert-lr-mult 0.1` | `heal-all-elr01` | every weight trained, experts at a tenth of the learning rate |
| `heal.py --lr 1e-4 --warmup 200 --expert-lr-mult 0.3` | `heal-all-lr1e-4-elr03` | all trained with the Stacks' best training settings, no distillation |
| `heal.py --lr 1e-4 --warmup 200 --expert-lr-mult 0.3 --kd 0.5` | `heal-all-lr1e-4-elr03-kd05` | the same, loss = half next-token, half KL from each sequence's own expert (as the Stacks' 2.8994 run) |
| `heal.py --train shared --lr 1e-4 --warmup 200 --kd 0.5` | `heal-shared-lr1e-4-kd05` | FFNs frozen, with distillation |
| `common.py` | (not a run) | shared loading, shared-part sources, `build_initial()` (the starting MoE) and pool-val scoring |
| `test_moe.py` | (not a run) | CPU checks on a tiny config: equivalence to gpt.GPT, dispatch, causality, active parameters, save/load, router fit |

    # on a laptop, before pushing (any Python with torch 2.10.0)
    python training_scripts/moe/test_moe.py

    ./lab run --method moe --variant init-check --hypothesis "..." \
        -- python training_scripts/moe/init_check.py --out '$LAB_OUT'
    # add --lambda-settings runs/<learned-lambda run>/merge_settings.json to include the learned merge

The matched dense control for the `heal-*` runs is in `training_scripts/dense/` (same script, `--arch dense`).

Every number used to choose is on pool-val (lib/data.py). dev is never read here.
