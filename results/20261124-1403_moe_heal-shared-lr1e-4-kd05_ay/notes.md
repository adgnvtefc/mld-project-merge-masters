# 20261124-1403_moe_heal-shared-lr1e-4-kd05_ay

Hypothesis: with the experts' FFNs frozen, distillation still helps the MoE

Status: killed at step 390 of 800 | no dev score

## Outcome

Not tested. Killed by hand (`./lab kill`) at step 390 so the instance could be stopped; no model was saved and
it was not scored on dev. Rerun from the start as
`20261130-1743_moe_heal-shared-lr1e-4-kd05_ay` (dev 2.9683).

## Observations

- Pool-val (router) up to the kill: 3.1828 (step 0), 3.0375 (100), 2.9963 (200), 2.9752 (300). All trained with
  distillation (`20261124-1247_moe_heal-all-lr1e-4-elr03-kd05_ay`) was at 3.0197, 2.9819 and 2.9608 at the same
  steps.
- KL term 0.367 at step 10, 0.181 at step 380. Throughput 21.9K tok/s.
- 0.333 A10G-h used.
