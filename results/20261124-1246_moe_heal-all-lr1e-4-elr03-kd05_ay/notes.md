# 20261124-1246_moe_heal-all-lr1e-4-elr03-kd05_ay

Hypothesis: distilling each sequence from its own expert improves the MoE beyond next-token training at the same settings

Status: failed at launch | no dev score

## Outcome

Not tested. The script exited on its first import (`ModuleNotFoundError: No module named 'numpy'`). This run was
launched with `./lab run` on the instance itself, outside the venv, so the launcher used the system Python, which
has no numpy or torch. Relaunched with the venv active as `20261124-1247_moe_heal-all-lr1e-4-elr03-kd05_ay`.

## Observations

- When launching on the instance, run `source ~/mld/venv/bin/activate` first; `./lab run` from the laptop uses
  the host's configured Python and is not affected.
