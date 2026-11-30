# 20261124-1247_moe_heal-all-lr1e-4-elr03-kd05_ay

Hypothesis: distilling each sequence from its own expert improves the MoE beyond next-token training at the same settings

Status: done | dev mean 2.9484

## Outcome

Supported. The Shared-Attention MoE, all trained for 800 steps with the Stacks' training settings (learning rate
1e-4, 200 warmup steps, experts' FFNs at 0.3x) and loss = half next-token, half KL(own expert || model), scores
2.9484 on dev. The same run without distillation (`20261124-1333_moe_heal-all-lr1e-4-elr03_ay`) scores 2.9785:
distillation is better on every dev window of every domain. Best MoE so far; 55% of the gap from the generalist
to the own-expert ceiling.

Dev, with the difference and its paired bootstrap 95% interval (negative = this run is better):

| | math | code | medicine | history | mean |
|---|---|---|---|---|---|
| dev | 2.8282 | 2.8797 | 2.7410 | 3.3446 | **2.9484** |
| vs same settings, no distillation (2.9785) | -0.024 [-0.025, -0.024] | -0.031 [-0.032, -0.030] | -0.026 [-0.027, -0.025] | -0.039 [-0.040, -0.038] | -0.030 [-0.031, -0.030] |
| vs MoE FFNs frozen, lr 3e-4 (2.9893) | -0.037 | -0.036 | -0.040 | -0.051 | -0.041 [-0.041, -0.040] |
| vs generalist (3.1555) | -0.313 [-0.329, -0.298] | -0.289 [-0.300, -0.278] | -0.046 [-0.054, -0.038] | -0.180 [-0.192, -0.168] | -0.207 [-0.213, -0.201] |
| vs Trained Generalist (control, 3.1186) | -0.228 | -0.207 | -0.081 | -0.166 | -0.170 [-0.175, -0.166] |
| vs Stacks, same settings with distillation (2.8994) | +0.037 [+0.027, +0.046] | +0.065 [+0.058, +0.072] | +0.044 [+0.037, +0.050] | +0.050 [+0.043, +0.057] | +0.049 [+0.045, +0.053] |
| windows better than generalist | 97% | 98% | 78% | 90% | |

Stacks run: `20261121-0619_routed_heal-all-rows8k-ffnlr03-kd05_hz`. Distilled Trained Generalist:
`20261130-1702_dense_heal-kd05-lr1e-4_ay` (3.0889, +0.141 against this run). FFNs frozen with distillation:
`20261130-1743_moe_heal-shared-lr1e-4-kd05_ay` (2.9683, +0.020).

Valid: 297,596,164 parameters, 124,714,752 active, causal. 2,627 s training (0.730 A10G-h).

## Observations

- Pool-val (router): 3.1828 (step 0), 3.0197, 2.9819, 2.9608, 2.9458, 2.9352, 2.9275, 2.9228, 2.9203 (step 800).
  The same settings without distillation: 3.0363 at step 100, 2.9517 at step 800. The gap between them grew
  from 0.017 at step 100 to 0.031 at step 800.
- KL term (training, per token): 0.366 at step 10, 0.139 at step 800.
- Oracle routing at step 800: 2.9087; the prefix router costs 0.012. Router accuracy 0.955 to 0.959.
- Medicine beats the generalist (-0.046); the earlier MoE runs were level with or worse than it.
- Throughput 20.5K tok/s, against 31K without distillation (four teacher forward passes per micro-batch).
- Dev is 0.028 above the final pool-val router score.
- Two earlier launches of this variant failed before training (`20261124-1245`, `20261124-1246`); see their notes.
- One seed.
