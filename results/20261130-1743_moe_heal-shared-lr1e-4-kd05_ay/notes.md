# 20261130-1743_moe_heal-shared-lr1e-4-kd05_ay

Hypothesis: with the experts' FFNs frozen, distillation still helps the MoE

Status: done | dev mean 2.9683

## Outcome

Not tested directly: there is no FFNs-frozen run at learning rate 1e-4 without distillation. The Shared-Attention
MoE with the experts' FFNs frozen, trained for 800 steps (learning rate 1e-4, 200 warmup steps, loss = half
next-token, half KL(own expert || model)), scores 2.9683 on dev. That is 0.021 better than FFNs frozen at lr 3e-4
without distillation (`20261119-0423_moe_heal-shared_ay`, 2.9893; two settings differ) and 0.020 worse than all
trained with distillation (`20261124-1247_moe_heal-all-lr1e-4-elr03-kd05_ay`, 2.9484), which is better on every dev
window. 50% of the gap from the generalist to the own-expert ceiling.

Rerun of `20261124-1403_moe_heal-shared-lr1e-4-kd05_ay`, which was killed at step 390.

Dev, with the difference and its paired bootstrap 95% interval (negative = this run is better):

| | math | code | medicine | history | mean |
|---|---|---|---|---|---|
| dev | 2.8475 | 2.9001 | 2.7597 | 3.3659 | **2.9683** |
| vs all trained, with distillation (2.9484) | +0.019 [+0.019, +0.020] | +0.020 [+0.020, +0.021] | +0.019 [+0.018, +0.019] | +0.021 [+0.021, +0.022] | +0.020 [+0.020, +0.020] |
| vs all trained, no distillation, lr 1e-4 (2.9785) | -0.005 [-0.006, -0.004] | -0.011 [-0.011, -0.010] | -0.007 [-0.008, -0.007] | -0.018 [-0.019, -0.017] | -0.010 [-0.011, -0.010] |
| vs FFNs frozen, no distillation, lr 3e-4 (2.9893) | -0.018 [-0.019, -0.017] | -0.016 [-0.016, -0.015] | -0.021 [-0.022, -0.020] | -0.029 [-0.030, -0.028] | -0.021 [-0.022, -0.021] |
| vs generalist (3.1555) | -0.294 [-0.310, -0.279] | -0.269 [-0.279, -0.258] | -0.027 [-0.035, -0.019] | -0.159 [-0.171, -0.147] | -0.187 [-0.193, -0.181] |
| vs Trained Generalist (control), distilled (3.0889) | -0.192 [-0.204, -0.180] | -0.168 [-0.176, -0.160] | -0.020 [-0.027, -0.012] | -0.103 [-0.112, -0.095] | -0.121 [-0.125, -0.116] |
| vs Stacks, all trained with distillation (2.8994) | +0.056 [+0.046, +0.065] | +0.086 [+0.078, +0.093] | +0.062 [+0.055, +0.069] | +0.071 [+0.064, +0.079] | +0.069 [+0.065, +0.073] |
| windows better than generalist | 97% | 98% | 70% | 89% | |

Runs: all trained, no distillation `20261124-1333_moe_heal-all-lr1e-4-elr03_ay`; distilled Trained Generalist
`20261130-1702_dense_heal-kd05-lr1e-4_ay`; Stacks `20261121-0619_routed_heal-all-rows8k-ffnlr03-kd05_hz`.

Valid: 297,596,164 parameters, 124,714,752 active, causal. 2,421 s training (0.672 A10G-h).

## Observations

- Pool-val (router): 3.1828 (step 0), 3.0376, 2.9963, 2.9751, 2.9611, 2.9518, 2.9460, 2.9420, 2.9404 (step 800).
  The killed run matched it to the fourth decimal up to step 300 (2.9752). All trained with distillation ended at
  2.9203.
- Oracle routing at step 800: 2.9277; the prefix router costs 0.013. Router accuracy 0.955 to 0.959.
- KL term (training, per token): 0.367 at step 10, 0.157 at step 800 (all trained: 0.139).
- With distillation, all trained beats FFNs frozen by 0.020; at lr 3e-4 without distillation FFNs frozen was
  better by 0.020 (2.9893 vs 3.0089).
- Throughput 21.9K tok/s.
- Dev is 0.028 above the final pool-val router score.
- One seed.
