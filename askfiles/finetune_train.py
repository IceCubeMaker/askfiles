#!/usr/bin/env python3
"""Portable fine-tuner for askfiles' Laya model.

Standalone: only needs `laya`, `torch` and `transformers` (no askfiles). It
reads a session directory produced by `askfiles finetune` (train.jsonl /
val.jsonl, cases of the form {state, questions, gold}) and writes a checkpoint
in the exact layout `laya.load(dir)` expects, so askfiles can point its
`finetuned` config at it.

The training loop mirrors Convai Innovations' official Laya fine-tuning
notebook (RLCD: policy-gradient with strictly-proper-scoring-rule rewards,
plus a soft cross-entropy term), reduced to a single process so it runs on one
GPU (or, very slowly, on CPU).

Example (on a machine with a real GPU):

    laya-train train_laya.py --session ~/.local/share/askfiles/finetune/<id> \
                             --out ~/.local/share/askfiles/models/<name>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch


def _load_base(base: str, token: str | None):
    """Return (model_dir, tokenizer, cfg) for a HF repo id or a local dir."""
    from transformers import AutoTokenizer
    from laya.agent import _fix_tokenizer_config

    if os.path.isdir(base):
        model_dir = base
    else:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(base, token=token)
    _fix_tokenizer_config(model_dir)
    tok = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
    with open(os.path.join(model_dir, "rl_agent_config.json")) as f:
        cfg = json.load(f)
    return model_dir, tok, cfg


def build_items(cases: list[dict], tok, cfg) -> list[dict]:
    from laya.common import QTYPES, build_sequence, render_options

    items: list[dict] = []
    for case in cases:
        state = case["state"]
        for qid, q in case["questions"].items():
            gold = case["gold"].get(qid)
            if gold is None:
                continue
            if q["type"] == "noul":
                p = float(gold.get("noul", 0.5))
                target = [1.0 - p, p]
            else:
                probs = gold.get("probabilities") or {}
                keys = list(q.get("criteria", {}).keys()) if isinstance(q.get("criteria"), dict) else []
                target = [float(probs.get(k, 0.0)) for k in keys] or [0.5, 0.5]
            s = sum(target)
            target = [v / s for v in target] if s > 0 else [1.0 / len(target)] * len(target)
            label = target.index(max(target))
            internal = {"t": q["type"], "ins": q["instructions"], "crit": q.get("criteria")}
            k = len(render_options(internal))
            seq, markers = build_sequence(tok, state, internal, cfg["max_len"], cfg["head_max_len"])
            if len(markers) != k:
                continue
            items.append(
                {"ids": seq, "markers": markers, "qtype": QTYPES[q["type"]],
                 "target": target, "label": label}
            )
    return items


def collate(items: list[dict], pad_id: int) -> dict:
    n, L = len(items), max(len(it["ids"]) for it in items)
    kmax = max(len(it["markers"]) for it in items)
    ids = torch.full((n, L), pad_id, dtype=torch.long)
    att = torch.zeros((n, L), dtype=torch.long)
    mpos = torch.zeros((n, kmax), dtype=torch.long)
    mmask = torch.zeros((n, kmax), dtype=torch.bool)
    target = torch.zeros((n, kmax), dtype=torch.float32)
    for i, it in enumerate(items):
        ids[i, : len(it["ids"])] = torch.tensor(it["ids"])
        att[i, : len(it["ids"])] = 1
        k = len(it["markers"])
        mpos[i, :k] = torch.tensor(it["markers"])
        mmask[i, :k] = True
        target[i, : len(it["target"])] = torch.tensor(it["target"], dtype=torch.float32)
    return {
        "input_ids": ids, "attention_mask": att, "marker_pos": mpos,
        "marker_mask": mmask, "target": target,
        "qtype": torch.tensor([it["qtype"] for it in items]),
    }


def fit_temperature(preds: list[tuple[list[float], list[float]]]) -> float:
    """Fit one scalar temperature (stored as log_t, so it stays positive) that
    minimises the negative log-likelihood of the targets under softmax(logits /
    T). The shipped checkpoints are over-confident (mean ECE ~0.47); refitting
    temperatures is what takes them to ~0.08. Returns 1.0 with too little
    held-out data."""
    if len(preds) < 10:
        return 1.0
    kmax = max(len(z) for z, _ in preds)
    Z = torch.full((len(preds), kmax), -1e4)
    T = torch.zeros((len(preds), kmax))
    for i, (z, t) in enumerate(preds):
        Z[i, :len(z)] = torch.tensor(z)
        T[i, :len(t)] = torch.tensor(t, dtype=torch.float32)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = -(T * torch.log_softmax(Z / log_t.exp(), -1)).sum(-1).mean()
        loss.backward()
        return loss

    opt.step(closure)
    # Laya clamps applied temperatures to [0.5, 5.0]; stay inside that so what
    # we store is exactly what inference uses.
    return float(torch.clamp(log_t.exp(), 0.5, 5.0).item())


def collect_predictions(model, items, tok, device, batch=16):
    model.eval()
    preds: list[tuple[list[float], list[float]]] = []
    with torch.no_grad():
        for i in range(0, len(items), batch):
            b = collate(items[i:i + batch], tok.pad_token_id)
            logits, _ = model(
                b["input_ids"].to(device), b["attention_mask"].to(device),
                b["marker_pos"].to(device), b["marker_mask"].to(device), b["qtype"].to(device),
            )
            logits = logits.float().cpu()
            for r, it in enumerate(items[i:i + batch]):
                k = len(it["markers"])
                preds.append((logits[r, :k].tolist(), list(it["target"][:k])))
    return preds


@torch.no_grad()
def evaluate(model, items, tok, device, batch=16, temperature=None):
    """Accuracy + ECE, optionally after applying a calibration temperature."""
    from laya.common import ece_score

    model.eval()
    correct, confs = [], []
    for i in range(0, len(items), batch):
        b = collate(items[i:i + batch], tok.pad_token_id)
        logits, _ = model(
            b["input_ids"].to(device), b["attention_mask"].to(device),
            b["marker_pos"].to(device), b["marker_mask"].to(device), b["qtype"].to(device),
        )
        logits = logits.float().cpu()
        if temperature:
            logits = logits / temperature
        for r, it in enumerate(items[i:i + batch]):
            k = len(it["markers"])
            z = logits[r, :k]
            p_true = float(torch.softmax(z, -1)[1]) if k >= 2 else 1.0
            pred = 1 if p_true >= 0.5 else 0
            correct.append(1.0 if pred == it["label"] else 0.0)
            confs.append(max(p_true, 1.0 - p_true))
    acc = sum(correct) / max(1, len(correct))
    return acc, ece_score(torch.tensor(confs).numpy(), torch.tensor(correct).numpy())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="askfiles finetune session dir (train.jsonl/val.jsonl)")
    ap.add_argument("--out", required=True, help="output checkpoint dir (laya.load-able)")
    ap.add_argument("--base", default="convaiinnovations/laya", help="base model HF id or local dir")
    ap.add_argument("--device", default="", help="'' = auto, or 'cuda'/'cpu'")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4, help="GRPO baseline samples")
    ap.add_argument("--lr-encoder", type=float, default=2.5e-5)
    ap.add_argument("--lr-head", type=float, default=1.0e-4)
    ap.add_argument("--sigma-start", type=float, default=0.4)
    ap.add_argument("--sigma-end", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--token", default=None, help="HF token if needed")
    args = ap.parse_args()

    from safetensors.torch import load_file, save_file
    from laya.common import QTYPES, build_model, proper_reward

    session = Path(args.session).expanduser()
    out = Path(args.out).expanduser()
    train_cases = [json.loads(l) for l in (session / "train.jsonl").read_text().splitlines() if l.strip()]
    val_cases = [json.loads(l) for l in (session / "val.jsonl").read_text().splitlines() if l.strip()]

    model_dir, tok, cfg = _load_base(args.base, args.token)
    cfg.setdefault("max_len", 512)
    cfg.setdefault("head_max_len", 192)
    cfg["gradient_checkpointing"] = True

    train_items = build_items(train_cases, tok, cfg)
    val_items = build_items(val_cases, tok, cfg)
    print(f"train items: {len(train_items)}  val items: {len(val_items)}")
    if not train_items:
        raise SystemExit("No training items -- the session has no usable labels.")

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    model = build_model(cfg, encoder_dir=os.path.join(model_dir, "encoder"))
    model.load_state_dict(load_file(os.path.join(model_dir, "model.safetensors")), strict=True)
    try:
        model.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        pass
    model.head_checkpointing = True
    model.to(device).train()

    enc = [p for n, p in model.named_parameters() if "encoder." in n]
    head = [p for n, p in model.named_parameters() if "encoder." not in n]
    opt = torch.optim.AdamW(
        [{"params": enc, "lr": args.lr_encoder}, {"params": head, "lr": args.lr_head}],
        weight_decay=0.01)
    updates = max(1, (len(train_items) // (args.micro_batch * args.grad_accum)) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=1e-6)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    amp_dtype = torch.float16

    rng = random.Random(args.seed)
    t0 = time.time()
    for epoch in range(args.epochs):
        rng.shuffle(train_items)
        sigma = args.sigma_start + (args.sigma_end - args.sigma_start) * epoch / max(1, args.epochs - 1)
        opt.zero_grad(set_to_none=True)
        accum = 0
        for b in range(0, len(train_items), args.micro_batch):
            chunk = train_items[b:b + args.micro_batch]
            if not chunk:
                continue
            batch = collate(chunk, tok.pad_token_id)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                logits, _ = model(
                    batch["input_ids"].to(device), batch["attention_mask"].to(device),
                    batch["marker_pos"].to(device), batch["marker_mask"].to(device),
                    batch["qtype"].to(device),
                )
            logits = logits.float()
            mask = batch["marker_mask"].to(device)
            target = batch["target"].to(device)
            k = mask.sum(-1, keepdim=True).float()

            eps = torch.randn((args.group_size,) + logits.shape, device=device) * sigma * mask
            eps = (eps - eps.sum(-1, keepdim=True) / k) * mask
            z = logits.detach().unsqueeze(0) + eps
            q = torch.softmax(z.masked_fill(~mask, -1e4), -1)
            with torch.no_grad():
                r = proper_reward(q, target.unsqueeze(0), batch["qtype"].to(device), mask,
                                  w_sph=0.75, w_rps=1.0)
                adv = r - r.mean(0, keepdim=True)
                adv = adv / (adv.std() + 1e-6)

            logp = -(((z - logits.unsqueeze(0)) ** 2) * mask).sum(-1) / (2 * sigma ** 2)
            loss_rl = -(adv * logp).mean()
            loss_ce = -(target * torch.log_softmax(logits.masked_fill(~mask, -1e4), -1)).sum(-1).mean()
            loss = (loss_rl + loss_ce) / args.grad_accum

            scaler.scale(loss).backward()
            accum += 1
            if accum % args.grad_accum == 0 or (b + args.micro_batch) >= len(train_items):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
        print(f"epoch {epoch + 1}/{args.epochs} done in {time.time() - t0:.1f}s (sigma={sigma:.3f})")

    # Post-training temperature calibration on the held-out val split -- the
    # model card's highest-value fix (shipped checkpoints are over-confident).
    temps = [1.0, 1.0, 1.0]
    if val_items:
        preds = collect_predictions(model, val_items, tok, device)
        qtypes = [it["qtype"] for it in val_items]
        by_type: dict[int, list[tuple[list[float], list[float]]]] = {}
        for qt, pred in zip(qtypes, preds):
            by_type.setdefault(qt, []).append(pred)
        for qt, group in by_type.items():
            temps[qt] = fit_temperature(group)
        print("fitted temperatures (choice, score, noul): "
              f"[{', '.join(f'{t:.3f}' for t in temps)}]")
        raw_acc, raw_ece = evaluate(model, val_items, tok, device)
        cal_acc, cal_ece = evaluate(model, val_items, tok, device, temperature=temps[QTYPES["noul"]])
        print(f"val accuracy {cal_acc:.3f}  ECE raw {raw_ece:.3f} -> calibrated {cal_ece:.3f}")

    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.half().contiguous().cpu() for k, v in model.state_dict().items()},
              os.path.join(out, "model.safetensors"))
    model.encoder.config.save_pretrained(os.path.join(out, "encoder"))
    tok.save_pretrained(os.path.join(out, "tokenizer"))
    cfg["fine_tuned"] = True
    cfg["fine_tuned_for"] = "askfiles"
    cfg["temperature"] = temps
    with open(os.path.join(out, "rl_agent_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"saved fine-tuned checkpoint to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
