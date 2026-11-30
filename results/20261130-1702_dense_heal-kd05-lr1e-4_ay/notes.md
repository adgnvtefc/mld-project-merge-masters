# 20261130-1702_dense_heal-kd05-lr1e-4_ay

Hypothesis: the generalist distilled from each sequence's own expert improves less than the distilled MoE (2.9484)

Status: done | dev mean 3.0889

## Outcome

Supported. The generalist, trained with the same loop, data, steps and settings as the distilled MoE (learning
rate 1e-4, 200 warmup steps, loss = half next-token, half KL(own expert || model)), scores 3.0889 on dev: 0.067
better than the generalist and 0.141 worse than the distilled MoE (`20261124-1247_moe_heal-all-lr1e-4-elr03-kd05_ay`,
2.9484). It is the first Distillation result: 18% of the gap from the generalist to the own-expert ceiling, against
55% for the distilled MoE.

Dev, with the difference and its paired bootstrap 95% interval (negative = this run is better):

| | math | code | medicine | history | mean |
|---|---|---|---|---|---|
| dev | 3.0391 | 3.0681 | 2.7793 | 3.4693 | **3.0889** |
| vs generalist (3.1555) | -0.102 [-0.106, -0.099] | -0.101 [-0.104, -0.097] | -0.007 [-0.009, -0.006] | -0.056 [-0.059, -0.052] | -0.067 [-0.068, -0.065] |
| vs Trained Generalist (control), lr 3e-4, no distillation (3.1186) | -0.017 [-0.018, -0.016] | -0.018 [-0.019, -0.017] | -0.043 [-0.043, -0.042] | -0.041 [-0.042, -0.040] | -0.030 [-0.030, -0.029] |
| vs distilled MoE, all trained (2.9484) | +0.211 [+0.199, +0.224] | +0.188 [+0.180, +0.196] | +0.038 [+0.031, +0.045] | +0.125 [+0.116, +0.134] | +0.141 [+0.136, +0.145] |
| vs distilled MoE, FFNs frozen (2.9683) | +0.192 [+0.180, +0.204] | +0.168 [+0.160, +0.176] | +0.020 [+0.012, +0.027] | +0.103 [+0.095, +0.112] | +0.121 [+0.116, +0.125] |
| windows better than generalist | 99% | 99% | 71% | 92% | |

Runs: Trained Generalist (control) `20261119-0450_dense_heal-ce_ay`; FFNs frozen
`20261130-1743_moe_heal-shared-lr1e-4-kd05_ay`.

Valid: 125,226,240 parameters, 123,532,032 active, causal. 2,370 s training (0.658 A10G-h).

## Observations

- The comparison with the Trained Generalist (control) changes two things at once (learning rate and warmup, and
  distillation), so the -0.030 does not separate them.
- Pool-val: 3.1305 (step 0), 3.1214, 3.1159, 3.1033, 3.0909, 3.0802, 3.0721, 3.0658, 3.0624 (step 800). It fell at
  every validation; the lr 3e-4 control rose to 3.2138 at step 100 and passed its start only between steps 500 and
  600.
- Medicine now beats the generalist (-0.007); the lr 3e-4 control was worse on it (+0.035).
- KL term (training, per token): 0.424 at step 10, 0.347 at step 800. The distilled MoE ended at 0.139.
- Throughput 22.3K tok/s.
- Dev is 0.026 above the final pool-val score.
- One seed.
