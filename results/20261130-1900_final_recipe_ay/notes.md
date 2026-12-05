# 20261130-1900_final_recipe_ay

Hypothesis: the standalone final script reproduces the chosen recipe: build fingerprint c8125bbd2bbcc065, about 99 minutes, dev within 0.005 of 2.8880

Status: done | dev mean 2.8879

## Outcome

Supported. `training_scripts/final/train.py`, run with its defaults (only `--out`), scores 2.8879 on dev against
2.8880 for the original run of the recipe (`20261121-0736_routed_heal-all-rows8k-ffnlr03-kd05-1600_hz`):
-0.00002 [-0.00006, +0.00002], far inside the 0.005 the course allows between a rerun and the reported score. The
build gave the recorded weights fingerprint, and the whole script took 100.1 minutes.

Dev, with the difference and its paired bootstrap 95% interval (negative = this run is better):

| | math | code | medicine | history | mean |
|---|---|---|---|---|---|
| dev | 2.7818 | 2.8043 | 2.6864 | 3.2792 | **2.8879** |
| vs original run (2.8880) | +0.00003 [-0.00005, +0.00010] | -0.00007 [-0.00014, +0.00001] | -0.00001 [-0.00008, +0.00007] | -0.00004 [-0.00012, +0.00003] | -0.00002 [-0.00006, +0.00002] |

Valid: 299,994,524 parameters, 148,639,294 active, causal. 6,012 s training as the launcher counts it (1.670
A10G-h).

## Observations

- Build: fingerprint `c8125bbd2bbcc065` (matches), FFN widths identical to the original for all four experts,
  130.3 s (original 130.3 s).
- The script's own limit check before training: 299,994,524 parameters, about 148.6M active, causal (cuts 112, 225,
  512, 1024, 1536).
- Pool-val (router): 2.9579 (step 0, identical), 2.8969 (400; original 2.8969), 2.8797 (800; 2.8798), 2.8685
  (1200; 2.8688), 2.8631 (1600; 2.8632). Step-10 training loss 1.5516 against 1.5517: GPU training is not
  bit-identical, as expected.
- The largest difference on any single dev window is 0.0030.
- Time: whole script 100.1 minutes (build 2.2, training 97.7), on our instance with torch and the data already
  installed. Launch to end of dev scoring: 103.1 minutes. Throughput 17.9K tok/s (original 18.1K).
- Not tested: a fresh g5.xlarge (setup time is not included above) and a different seed.
- Run from commit `7d70fad`, clean tree.
