"""
Final recipe: Pruned Expert Stacks, built from the provided models and trained with distillation, in one script.

    python3 training_scripts/final/train.py --out runs/final
    python3 code/create_submission.py runs/final

It needs only the provided files (models/, pool/, code/gpt.py and code/create_submission.py from the course
repository), torch 2.10.0 and numpy, and no network. With no arguments besides --out it runs the chosen recipe:
dev 2.8880 in run 20261121-0736_routed_heal-all-rows8k-ffnlr03-kd05-1600_hz, about 99 minutes on one A10G
(2 minutes to build, 97 to train). Every seed is fixed (--seed, default 0). Pool-val is the last 2M tokens of each
pool file; dev is never read.

1. Build (no training, deterministic). For each expert, rank its FFN neurons by a taylor score (|activation x
   gradient|) on 128 of its own pool train windows, keep the top 18,567 across all layers so four experts fit in
   300M parameters, and refit each layer's output by least squares. Shared word and position embeddings are the
   four experts' average; each expert gets a rank-32 correction toward its own embeddings (truncated SVD of the
   difference) and its own rows for its 8,192 most frequent pool train tokens. Each expert keeps its own
   attention and LayerNorms. The log prints a fingerprint of the built weights: c8125bbd2bbcc065 on an A10G.
2. Router (no parameters). For the first 224 tokens all four experts run and their predictions are mixed by how
   well each has predicted the text so far; at token 224 the text commits to the best expert. About 148.6M active
   parameters per token (limit 150M).
3. Train 1,600 steps of 32 x 2,048 tokens (8 from each domain), each text routed to its own domain's expert.
   Loss = 0.5 next-token cross-entropy + 0.5 KL(that domain's unpruned expert || model). AdamW with the models'
   muP groups, peak learning rate 1e-4 (the experts' FFNs at 0.3x), 200 warmup steps then linear decay to zero.
4. Save model.pt, config.json and model_def.py (this folder's), the solution directory create_submission.py reads.

The code is the team's research code (training_scripts/routed/build.py and heal.py, training_scripts/pruning/
prune_sweep.py and assemble_oracle.py, lib/data.py, training_scripts/merging/merging.py) gathered into one file,
with the recipe's settings as defaults and only the branches the recipe uses.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS for the build (before CUDA starts)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DOMAINS = ["math", "code", "medicine", "history"]
VOCAB = 50257
T = 2048
VAL_TOKENS = 2_000_000  # pool-val: the last 2M tokens of each pool file
LIMIT_TOTAL, LIMIT_ACTIVE = 300_000_000, 150_000_000
EMBEDDINGS = ("transformer.wte.weight", "transformer.wpe.weight")
TAYLOR_GROUP = 4  # windows per |sum h*g| term of the taylor score
MIN_LAYER_KEEP = 0.05  # every layer keeps at least this share of its FFN neurons
EXPECTED_FINGERPRINT = "c8125bbd2bbcc065"  # of the built weights with the default settings, on an A10G


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(HERE)),
                        help="the course repository: models/, pool/ and code/ (default: two levels above this file)")
    parser.add_argument("--rank", type=int, default=32, help="embedding correction rank per expert")
    parser.add_argument("--top-rows", type=int, default=8192, help="own word-embedding rows per expert")
    parser.add_argument("--commit", type=int, default=224, help="router commit point (tokens)")
    parser.add_argument("--calib-windows", type=int, default=128, help="own pool train windows per expert for pruning")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=32, help="2,048-token sequences per step")
    parser.add_argument("--micro-batch", type=int, default=4, help="sequences per forward pass, a multiple of 4")
    parser.add_argument("--lr", type=float, default=1e-4, help="peak learning rate (before the muP factors)")
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--kd", type=float, default=0.5, help="loss = (1 - kd) * next-token CE + kd * KL")
    parser.add_argument("--ffn-lr-mult", type=float, default=0.3, help="learning-rate factor for the experts' FFNs")
    parser.add_argument("--weight-decay", type=float, default=0.3816, help="the provided models' own")
    parser.add_argument("--val-every", type=int, default=400)
    parser.add_argument("--val-windows", type=int, default=32, help="pool-val windows per domain")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    assert args.batch_size % args.micro_batch == 0 and args.micro_batch % len(DOMAINS) == 0
    return args


ARGS = parse_args() if __name__ == "__main__" else None
ROOT = ARGS.root if ARGS else os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "code")]
import create_submission as official  # noqa: E402  (code/: the course's parameter, active-parameter and causal checks)
import gpt  # noqa: E402  (code/: the provided architecture and checkpoint format)
import model_def  # noqa: E402  (this folder: the Stacks module, copied into --out)


class Logger:
    """Prints and appends to <out>/train.log."""

    def __init__(self, out):
        os.makedirs(out, exist_ok=True)
        self.file = open(os.path.join(out, "train.log"), "w")
        self.start = time.time()

    def __call__(self, message):
        line = f"[{time.time() - self.start:7.1f}s] {message}"
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


def fmt(losses):
    return " | ".join(f"{d} {losses[d]:.4f}" for d in DOMAINS if d in losses) + f" | mean {losses['mean']:.4f}"


# ---- Data: pool train and pool-val ------------------------------------------------------------------------------

_TOKENS = {}


def pool(domain, split):
    """The train or val part of pool/<domain>.bin (a read-only memmap)."""
    if domain not in _TOKENS:
        path = os.path.join(ROOT, "pool", f"{domain}.bin")
        header = np.fromfile(path, dtype=np.int32, count=256)
        tokens = np.memmap(path, dtype=np.uint16, mode="r", offset=1024)
        assert header[0] == 20240520 and tokens.size == header[2], f"pool/{domain}.bin: not a token file"
        _TOKENS[domain] = tokens
    tokens = _TOKENS[domain]
    return tokens[:-VAL_TOKENS] if split == "train" else tokens[-VAL_TOKENS:]


def batch(domains, rng, device):
    """One random (T + 1)-token pool train window from each listed domain: inputs and next-token targets."""
    rows = []
    for d in domains:
        tokens = pool(d, "train")
        start = int(rng.integers(len(tokens) - T - 1))
        rows.append(np.asarray(tokens[start:start + T + 1], dtype=np.int64))
    xy = torch.from_numpy(np.stack(rows)).to(device)
    return xy[:, :-1], xy[:, 1:]


def val_windows(domain, windows):
    """`windows` non-overlapping T-token windows spread evenly over the domain's pool-val, as [n, T + 1] int64."""
    tokens = pool(domain, "val")
    n = min(windows, (len(tokens) - 1) // T)
    starts = np.linspace(0, len(tokens) - T - 1, n).astype(np.int64) if n > 1 else np.zeros(1, dtype=np.int64)
    return torch.from_numpy(np.stack([np.asarray(tokens[s:s + T + 1], dtype=np.int64) for s in starts]))


# ---- Provided checkpoints ---------------------------------------------------------------------------------------

def load_checkpoint(name, device):
    header, params = gpt.read_checkpoint(os.path.join(ROOT, "models", f"{name}.bin"))
    return header, {k: v.to(device) for k, v in params.items()}


def new_model(header, device):
    return gpt.GPT(gpt.config_from_header(header)).to(device).eval()


@torch.no_grad()
def set_params(model, params):
    """Copy checkpoint-format params into the module (the embedding drops its padded rows)."""
    for name, p in model.named_parameters():
        p.copy_(params[name][:p.shape[0]])
    return model


# ---- 1. Build: prune each expert's FFN (taylor score, global allocation, least-squares refit) ------------------

def fc(i):
    return f"transformer.h.{i}.mlp.c_fc"


def proj(i):
    return f"transformer.h.{i}.mlp.c_proj"


def calibration_stats(model, params, domain, windows, seed, device):
    """Per layer: Gram E[h h^T] (fp64), mean E[h], and taylor: the sum over consecutive groups of TAYLOR_GROUP own
    pool train windows of |sum of h*g over the group|. Bit-identical from run to run: deterministic mode and the
    plain-math attention kernel (whose backward does not accumulate in a varying order), one window at a time."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with sdpa_kernel(SDPBackend.MATH):
            return _calibration_stats(model, params, domain, windows, 1, seed, device)
    finally:
        torch.use_deterministic_algorithms(previous)


def _calibration_stats(model, params, domain, windows, batch_size, seed, device):
    set_params(model, params)
    for p in model.parameters():
        p.requires_grad_(False)
    model.transformer.wte.weight.requires_grad_(True)  # so the graph reaches every activation
    tokens = pool(domain, "train")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(tokens) - T - 1, size=windows)
    L, H = len(model.transformer.h), model.transformer.h[0].mlp.c_fc.out_features
    gram = [torch.zeros(H, H, dtype=torch.float64, device=device) for _ in range(L)]
    total = [torch.zeros(H, dtype=torch.float64, device=device) for _ in range(L)]
    taylor = [torch.zeros(H, dtype=torch.float64, device=device) for _ in range(L)]
    group = [torch.zeros(H, dtype=torch.float64, device=device) for _ in range(L)]
    captured = {}
    hooks = [block.mlp.c_proj.register_forward_hook(lambda _m, inp, _o, i=i: captured.__setitem__(i, inp[0]))
             for i, block in enumerate(model.transformer.h)]
    n = 0
    for b in range(0, windows, batch_size):
        xy = torch.from_numpy(np.stack([np.asarray(tokens[s:s + T + 1], dtype=np.int64)
                                        for s in starts[b:b + batch_size]])).to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(xy[:, :-1])
        loss = F.cross_entropy(logits[..., :VOCAB].float().reshape(-1, VOCAB), xy[:, 1:].reshape(-1),
                               reduction="sum")
        hs = [captured[i] for i in range(L)]
        grads = torch.autograd.grad(loss, hs)
        for i, (h, g) in enumerate(zip(hs, grads)):
            h2 = h.detach().reshape(-1, H).float()
            gram[i] += (h2.T @ h2).double()
            total[i] += h2.sum(0).double()
            per_window = (h.detach().float() * g.float()).sum(1).to(torch.float64)  # [windows in batch, H]
            for w, row in enumerate(per_window):
                group[i] += row
                if (b + w + 1) % TAYLOR_GROUP == 0 or b + w + 1 == windows:
                    taylor[i] += group[i].abs()
                    group[i].zero_()
        n += h2.shape[0]
        captured.clear()
    for hook in hooks:
        hook.remove()
    model.transformer.wte.weight.requires_grad_(False)
    return {"gram": [g / n for g in gram], "mean": [t / n for t in total], "taylor": taylor, "tokens": n}


def keep_masks(layer_scores, keep):
    """One ranking over all layers, with at least MIN_LAYER_KEEP of every layer kept."""
    H = layer_scores[0].numel()
    floor = max(1, round(MIN_LAYER_KEEP * H))
    masks = [torch.zeros(H, dtype=torch.bool, device=s.device).scatter_(0, s.topk(floor).indices, True)
             for s in layer_scores]
    budget = round(keep * H * len(layer_scores)) - floor * len(layer_scores)
    if budget > 0:
        flat = torch.cat([s.masked_fill(mk, -float("inf")) for s, mk in zip(layer_scores, masks)])
        chosen = torch.zeros_like(flat, dtype=torch.bool).scatter_(0, flat.topk(budget).indices, True)
        masks = [mk | c for mk, c in zip(masks, chosen.split(H))]
    return masks


def pruned_params(params, masks, stats, ridge=1e-6):
    """Refit each layer's c_proj [W_K, b] by least squares to reproduce the full layer's output on the calibration
    text (h augmented with a constant 1)."""
    out = dict(params)
    for i, keep in enumerate(masks):
        w = params[f"{proj(i)}.weight"].double()  # [C, H]
        b = params[f"{proj(i)}.bias"].double()
        H = w.shape[1]
        G = torch.zeros(H + 1, H + 1, dtype=torch.float64, device=w.device)
        G[:H, :H], G[:H, H], G[H, :H], G[H, H] = stats["gram"][i], stats["mean"][i], stats["mean"][i], 1.0
        kk = torch.cat([keep, torch.ones(1, dtype=torch.bool, device=w.device)])
        A = G[kk][:, kk]
        A = A + ridge * A.diagonal().mean() * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
        target = torch.cat([w, b[:, None]], 1) @ G[:, kk]  # [C, K+1]
        sol = torch.linalg.solve(A, target.T).T
        w_new = torch.zeros_like(w)
        w_new[:, keep] = sol[:, :-1]
        b_new = sol[:, -1]
        out[f"{proj(i)}.weight"] = w_new.to(params[f"{proj(i)}.weight"].dtype)
        out[f"{proj(i)}.bias"] = b_new.to(params[f"{proj(i)}.bias"].dtype)
    return out


def sizes(header):
    cfg = gpt.config_from_header(header)
    C, L, H, V, P = cfg.n_embd, cfg.n_layer, 4 * cfg.n_embd, gpt.VOCAB, cfg.block_size
    return {"C": C, "L": L, "H": H, "V": V, "P": P,
            "emb": V * C + P * C,                        # wte (also the LM head) and wpe
            "attn_ln": L * (4 * C * C + 4 * C + 4 * C),  # attention weights and biases, ln_1 and ln_2
            "ffn": L * (2 * C * H + H + C), "neuron": 2 * C + 1, "ln_f": 2 * C}


def budget(s, rank, rows):
    """Kept FFN neurons per expert (all layers), and the total and one expert's active parameters."""
    correction = rank * (s["V"] + s["C"]) + rank * (s["P"] + s["C"]) + rows * (s["C"] + 1)
    fixed = s["attn_ln"] + s["ln_f"] + s["L"] * s["C"] + correction  # c_proj biases stay whole
    kept = min((LIMIT_TOTAL - s["emb"] - 4 * fixed) // (4 * s["neuron"]), s["L"] * s["H"])
    total = s["emb"] + 4 * (fixed + kept * s["neuron"])
    active = s["V"] * s["C"] + rank * (s["V"] + 2 * s["C"]) + rows * s["C"] + s["L"] * 4 * s["C"] ** 2 + kept * 2 * s["C"]
    return kept, total, active


def factors(shared, own, rank):
    """(U * S, Vh) of the rank-r truncated SVD of own - shared."""
    U, S, Vh = torch.linalg.svd((own - shared).float(), full_matrices=False)
    return (U[:, :rank] * S[:rank]).contiguous(), Vh[:rank].contiguous()


def physical_expert(params, masks, L):
    """{per-layer key: tensor} with pruned neurons removed: c_fc rows and bias, c_proj columns."""
    out = {}
    for i, keep in enumerate(masks):
        p = f"transformer.h.{i}."
        for name in ("ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias", "attn.c_attn.weight", "attn.c_attn.bias",
                     "attn.c_proj.weight", "attn.c_proj.bias", "mlp.c_proj.bias"):
            out[f"h.{i}.{name}"] = params[p + name]
        out[f"h.{i}.mlp.c_fc.weight"] = params[p + "mlp.c_fc.weight"][keep]
        out[f"h.{i}.mlp.c_fc.bias"] = params[p + "mlp.c_fc.bias"][keep]
        out[f"h.{i}.mlp.c_proj.weight"] = params[p + "mlp.c_proj.weight"][:, keep]
    out["ln_f.weight"], out["ln_f.bias"] = params["transformer.ln_f.weight"], params["transformer.ln_f.bias"]
    return out


def top_tokens(domain, k, count_tokens=20_000_000):
    """The domain's k most frequent tokens in its first `count_tokens` pool train tokens (ties by token id)."""
    counts = np.bincount(np.asarray(pool(domain, "train")[:count_tokens], dtype=np.int64), minlength=gpt.VOCAB)
    return torch.from_numpy(np.argsort(-counts[:gpt.VOCAB], kind="stable")[:k].copy())


def build_stacks(rank, calib_windows, seed, dev, log, rows):
    """Pruned Expert Stacks from the provided checkpoints, deterministically. Returns (model on dev in eval mode,
    config dict, weights fingerprint). config["commit"] is 0; set it."""
    header, gen = load_checkpoint("generalist", dev)
    s = sizes(header)
    L, H, V = s["L"], s["H"], s["V"]
    kept, total, active = budget(s, rank, rows)
    log(f"budget: {kept:,} FFN neurons per expert ({kept / (L * H):.1%}), total {total:,}, one expert's active "
        f"{active / 1e6:.2f}M")
    experts = {d: load_checkpoint(f"expert_{d}", dev)[1] for d in DOMAINS}
    shared = {k: sum(experts[d][k] for d in DOMAINS) / len(DOMAINS) for k in EMBEDDINGS}
    del gen

    work = new_model(header, dev)
    state = {"wte.weight": shared["transformer.wte.weight"][:V], "wpe.weight": shared["transformer.wpe.weight"]}
    widths = []
    for e, d in enumerate(DOMAINS):
        stats = calibration_stats(work, experts[d], d, calib_windows, seed, dev)
        masks = keep_masks(stats["taylor"], kept / (L * H))
        params = pruned_params(experts[d], masks, stats)
        widths.append([int(k.sum()) for k in masks])
        log(f"{d}: FFN widths {widths[-1]} ({sum(widths[-1]):,} neurons)")
        for k, v in physical_expert(params, masks, L).items():
            state[f"experts.{e}.{k}"] = v
        if rank:
            for name, key in (("wte", "transformer.wte.weight"), ("wpe", "transformer.wpe.weight")):
                u, v = factors(shared[key], experts[d][key], rank)
                state[f"experts.{e}.{name}_u"] = u[:V] if name == "wte" else u
                state[f"experts.{e}.{name}_v"] = v
        if rows:
            ids = top_tokens(d, rows)
            state[f"experts.{e}.row_ids"] = ids.to(dev)
            state[f"experts.{e}.row_emb"] = experts[d]["transformer.wte.weight"][ids.to(dev)]
        del stats, params
        torch.cuda.empty_cache()
    del work, experts

    cfg = gpt.config_from_header(header)
    config = {"gpt_config": {"block_size": cfg.block_size, "vocab_size": cfg.vocab_size, "n_layer": cfg.n_layer,
                             "n_head": cfg.n_head, "n_embd": cfg.n_embd, "width_mult": cfg.width_mult,
                             "attn_mult": cfg.attn_mult},
              "widths": widths, "rank": rank, "rows": rows, "commit": 0, "domains": DOMAINS, "source": "expert-avg"}
    model = model_def.build(config)
    state = {k: (v.float() if v.dim() >= 2 else v).cpu() for k, v in state.items()}
    model.load_state_dict({k: (v if k.endswith("row_ids") else v.float()) for k, v in state.items()})
    model = model.to(dev).eval()
    digest = hashlib.sha256()
    for k in sorted(state):
        digest.update(k.encode())
        digest.update(state[k].contiguous().view(torch.uint8).numpy().tobytes())
    return model, config, digest.hexdigest()


# ---- 3. Training: muP optimizer groups, distillation loss, pool-val scoring ------------------------------------

def param_groups(model, weight_decay, ffn_lr_mult):
    """gpt.optimizer_groups' muP rules: hidden matrices lr / width_mult and decay x width_mult; embeddings plain;
    vectors undecayed. The embedding corrections and own rows go with the embeddings; the experts' FFNs get
    ffn_lr_mult."""
    w = model.config.width_mult
    spec = {"hidden": (1 / w, weight_decay * w), "embedding": (1.0, weight_decay), "vector": (1.0, 0.0),
            "ffn_hidden": (ffn_lr_mult / w, weight_decay * w), "ffn_vector": (ffn_lr_mult, 0.0)}
    groups = {k: [] for k in spec}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".mlp." in name:
            kind = "ffn_vector" if p.dim() < 2 else "ffn_hidden"
        elif p.dim() < 2:
            kind = "vector"
        elif name in ("wte.weight", "wpe.weight") or name.endswith(("_u", "_v", "row_emb")):
            kind = "embedding"
        else:
            kind = "hidden"
        groups[kind].append(p)
    return [{"params": ps, "lr_mult": spec[k][0], "weight_decay": spec[k][1], "name": k}
            for k, ps in groups.items() if ps]


def kd_backward(logits, x, y, teachers, kd, accum):
    """Backward pass for (1 - kd) * next-token CE + kd * KL(own unpruned expert || model), one sequence at a time so
    that only one sequence's [T, VOCAB] float tensors exist at once. The gradient with respect to the logits is
    (softmax(model) - target) / N with target = (1 - kd) * one-hot(y) + kd * softmax(teacher), so it is formed
    directly and pushed through the network with one backward call. Returns (per-token CE, loss)."""
    n = y.numel()
    grad = torch.zeros_like(logits)
    ce_all, loss = [], 0.0
    with torch.no_grad():
        for j in range(len(x)):
            with torch.autocast(logits.device.type, dtype=torch.bfloat16):
                t_logits = teachers[j % len(teachers)](x[j:j + 1])[0, :, :VOCAB]
            t_logp = F.log_softmax(t_logits.float(), -1)
            s_logp = F.log_softmax(logits[j, :, :VOCAB].float(), -1)
            ce = -s_logp.gather(-1, y[j][:, None]).squeeze(-1)
            kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1)
            loss += ((1 - kd) * ce.sum() + kd * kl.sum()).item() / n
            g = s_logp.exp() - kd * t_logp.exp()
            g[torch.arange(len(y[j]), device=g.device), y[j]] -= 1 - kd
            grad[j, :, :VOCAB] = (g / (n * accum)).to(grad.dtype)
            ce_all.append(ce)
            del t_logits, t_logp, s_logp, g
    logits.backward(grad)
    return torch.cat(ce_all), loss


@torch.no_grad()
def domain_loss(model, windows, route=None, batch_size=4):
    device = next(model.parameters()).device
    total = 0.0
    for i in range(0, len(windows), batch_size):
        xy = windows[i:i + batch_size].to(device)
        x, y = xy[:, :-1], xy[:, 1:]
        kw = {} if route is None else {"route": torch.full((len(x),), route, device=device)}
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(x, **kw)
        total += F.cross_entropy(logits[..., :VOCAB].float().reshape(-1, VOCAB), y.reshape(-1), reduction="sum").item()
    return total / (len(windows) * (windows.shape[1] - 1))


def with_mean(losses):
    return {**losses, "mean": float(np.mean([losses[d] for d in DOMAINS]))}


def main(args):
    script_start = time.time()
    log = Logger(args.out)
    log(f"settings: {json.dumps(vars(args))}")
    log(f"torch {torch.__version__} | {torch.cuda.get_device_name() if torch.cuda.is_available() else 'no GPU'}")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device

    # ---- 1. Build ---------------------------------------------------------------------------------------------
    model, config, fingerprint = build_stacks(args.rank, args.calib_windows, args.seed, device, log, args.top_rows)
    same = "matches the recorded build" if fingerprint[:16] == EXPECTED_FINGERPRINT else \
        f"differs from {EXPECTED_FINGERPRINT}, expected only with non-default settings or another GPU"
    log(f"weights fingerprint (sha256 of every built tensor): {fingerprint[:16]} ({same})")

    # ---- 2. Router, and the course's limits checked before training ------------------------------------------
    model.commit = config["commit"] = args.commit
    window = val_windows("math", 1)[0, :T].to(device)
    n_params = official.count_parameters(model)
    active = official.active_parameters(model, window, device)
    cuts = tuple(sorted(c for c in {max(1, args.commit // 2), args.commit + 1, 512, 1024, 1536} if c < T))
    is_causal = official.causal(model, window, cuts=cuts)
    log(f"limits: {n_params:,} parameters (limit {official.MAX_PARAMETERS:,}), about {active / 1e6:.1f}M active "
        f"(limit {LIMIT_ACTIVE / 1e6:.0f}M), causal {'yes' if is_causal else 'NO'} (cuts {cuts})")
    assert n_params <= official.MAX_PARAMETERS and active <= LIMIT_ACTIVE and is_causal

    teachers = []
    if args.kd > 0:  # each domain's own unpruned expert, frozen, in bf16
        for d in DOMAINS:
            header, params = load_checkpoint(f"expert_{d}", device)
            teacher = set_params(new_model(header, device), params).to(torch.bfloat16).eval()
            teacher.requires_grad_(False)
            teachers.append(teacher)
            del params
        log(f"distillation: weight {args.kd} on KL(own unpruned expert || model)")
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    log(f"Stacks: {sum(p.numel() for p in model.parameters()):,} parameters, "
        f"{sum(p.numel() for p in trainable):,} trained")

    val = {d: val_windows(d, args.val_windows) for d in DOMAINS}

    def validate(step):
        model.eval()
        out = {"oracle": with_mean({d: domain_loss(model, val[d], route=e) for e, d in enumerate(DOMAINS)}),
               "router": with_mean({d: domain_loss(model, val[d]) for d in DOMAINS})}
        log(f"step {step}: pool-val oracle {fmt(out['oracle'])}")
        log(f"step {step}: pool-val router {fmt(out['router'])}")
        model.train()
        return out

    # ---- 3. Train: AdamW with the muP groups, linear warmup then linear decay to zero --------------------------
    groups = param_groups(model, args.weight_decay, args.ffn_lr_mult)
    log("optimizer groups: " + ", ".join(f"{g['name']} ({sum(p.numel() for p in g['params']):,}, lr x{g['lr_mult']:.3g})"
                                         for g in groups))
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=device == "cuda")

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        return args.lr * (1 - (step - args.warmup) / max(1, args.steps - args.warmup))

    history = [validate(0)]
    accum = args.batch_size // args.micro_batch
    domains = [DOMAINS[j % len(DOMAINS)] for j in range(args.micro_batch)]  # one window per domain per micro-batch
    route = torch.tensor([j % len(DOMAINS) for j in range(args.micro_batch)], device=device)  # each to its own expert
    start, tokens = time.time(), 0
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step) * group["lr_mult"]
        step_loss, per_domain = 0.0, torch.zeros(len(DOMAINS))
        for _ in range(accum):
            x, y = batch(domains, rng, device)
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = model(x, route=route)
            if teachers:
                ce, loss = kd_backward(logits, x, y, teachers, args.kd, accum)
            else:
                ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
                loss = ce.mean()
                (loss / accum).backward()
                loss = loss.item()
            step_loss += loss / accum
            rows = ce.detach().view(len(x), -1).mean(dim=1).cpu()
            for j in range(len(x)):
                per_domain[j % len(DOMAINS)] += rows[j] / (accum * args.micro_batch / len(DOMAINS))
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        tokens += args.batch_size * T
        if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            elapsed = time.time() - start
            eta = (args.steps - step - 1) * elapsed / (step + 1)
            log(f"step {step + 1}/{args.steps} | loss {step_loss:.4f} | "
                + " ".join(f"{d} {per_domain[i]:.3f}" for i, d in enumerate(DOMAINS))
                + f" | lr {lr_at(step):.2e} | {tokens / elapsed / 1e3:.1f}K tok/s | eta {eta / 60:.1f} min")
        if (step + 1) % args.val_every == 0 and step + 1 != args.steps:
            history.append(validate(step + 1))

    # ---- 4. Final pool-val score and save ----------------------------------------------------------------------
    final = validate(args.steps)
    history.append(final)
    model.eval()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    shutil.copy(os.path.join(HERE, "model_def.py"), os.path.join(args.out, "model_def.py"))
    with open(os.path.join(args.out, "train_summary.json"), "w") as f:
        json.dump({"settings": vars(args), "start_fingerprint": fingerprint, "final": final, "history": history,
                   "tokens": tokens, "train_seconds": round(time.time() - start),
                   "script_seconds": round(time.time() - script_start)}, f, indent=2)
    log(f"saved {args.out} ({tokens / 1e6:.1f}M training tokens; training {(time.time() - start) / 60:.1f} min, "
        f"whole script {(time.time() - script_start) / 60:.1f} min)")


if __name__ == "__main__":
    main(ARGS)
