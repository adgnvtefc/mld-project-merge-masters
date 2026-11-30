# 20261124-1333_moe_heal-all-lr1e-4-elr03_ay

Hypothesis: the lower learning rate alone accounts for part of the MoE's gain, separate from distillation

Status: done | dev mean 2.9785

## Outcome

Supported. The Shared-Attention MoE, all trained for 800 steps with next-token loss only, at the Stacks' training
settings (learning rate 1e-4 instead of 3e-4, 200 warmup steps instead of 30, experts' FFNs at 0.3x) scores
2.9785 on dev, against 3.0089 for the same training at the earlier settings (`20261119-0352_moe_heal-all_ay`):
-0.030. This is the no-distillation control for `20261124-1247_moe_heal-all-lr1e-4-elr03-kd05_ay` (2.9484).

Dev, with the difference and its paired bootstrap 95% interval (negative = this run is better):

| | math | code | medicine | history | mean |
|---|---|---|---|---|---|
| dev | 2.8525 | 2.9106 | 2.7670 | 3.3840 | **2.9785** |
| vs all trained, lr 3e-4 (3.0089) | -0.035 [-0.036, -0.033] | -0.022 [-0.023, -0.020] | -0.034 [-0.036, -0.033] | -0.031 [-0.032, -0.029] | -0.030 [-0.031, -0.030] |
| vs FFNs frozen, lr 3e-4 (2.9893) | -0.013 | -0.005 | -0.014 | -0.011 | -0.011 [-0.011, -0.010] |
| vs generalist (3.1555) | -0.289 [-0.305, -0.274] | -0.258 [-0.269, -0.248] | -0.020 [-0.028, -0.012] | -0.141 [-0.152, -0.130] | -0.177 [-0.183, -0.171] |
| vs Stacks, same settings (2.9242) | +0.040 [+0.030, +0.049] | +0.075 [+0.068, +0.083] | +0.046 [+0.039, +0.052] | +0.056 [+0.048, +0.064] | +0.054 [+0.050, +0.058] |
| windows better than all trained, lr 3e-4 | 98% | 93% | 99% | 97% | |

Stacks run: `20261121-0426_routed_heal-all-rows8k-ffnlr03_hz`.

Valid: 297,596,164 parameters, 124,714,752 active, causal. 1,719 s training (0.478 A10G-h).

## Observations

- Pool-val (router): 3.1828 (step 0), 3.0363, 3.0099, 2.9942, 2.9800, 2.9687, 2.9606, 2.9546, 2.9517 (step 800).
  At lr 3e-4 the same training was at 3.1425 at step 100 and 2.9786 at step 800.
- Two settings changed together (learning rate and warmup; experts' FFN factor 1.0 to 0.3), so this run does not
  separate them.
- Oracle routing at step 800: 2.9395; the prefix router costs 0.012. Router accuracy 0.955 to 0.958.
- All trained now beats FFNs frozen at lr 3e-4 (2.9893); FFNs frozen has not been run at lr 1e-4 without
  distillation.
- The MoE trails the Stacks at the same settings by 0.054, about the same as with distillation (0.049).
- Throughput 31K tok/s. One seed.
