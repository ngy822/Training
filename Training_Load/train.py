"""Train Eq. (19) / Algorithm 1 and the two Eq. (24)-(28) residual branches."""
import argparse
import copy
import json
import os
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from models import BasePINN, ResidualTCN
from signals import AXES, config_from, load_trial, lowpass


def smape(pred, target):
    return (2 * (pred - target).abs() / (pred.abs() + target.abs()).clamp_min(1e-8)).mean()


def fit_stage(model, train_data, val_data, loss_fn, limit, cfg, device, name):
    train_loader = DataLoader(train_data, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=cfg["batch_size"])
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    @torch.no_grad()
    def validation_loss():
        model.eval()
        return sum(loss_fn(model(x.to(device)), y.to(device)).item() * len(y)
                   for x, y in val_loader) / len(val_data)

    initial = validation_loss()
    if not np.isfinite(initial):
        raise ValueError(f"{name}: initial validation loss is non-finite")
    saved, best, anchor, stale, history = copy.deepcopy(model.state_dict()), initial, initial, 0, []
    for epoch in range(1, limit + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device)), y.to(device))
            if not torch.isfinite(loss):
                raise ValueError(f"{name}: training loss became non-finite")
            loss.backward()
            optimizer.step()
        value = validation_loss()
        if not np.isfinite(value):
            raise ValueError(f"{name}: validation loss became non-finite")
        history.append(value)
        if value < best:
            saved, best = copy.deepcopy(model.state_dict()), value
        if value < anchor - cfg["min_improvement"]:
            anchor, stale = value, 0
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    model.load_state_dict(saved)
    print(f"{name}: epochs={epoch}, best validation={best:.6g}", flush=True)
    return {"stage": name, "initial_validation": initial, "validation_loss": history, "best": best,
            "stop": "patience" if stale >= cfg["patience"] else "epoch_limit"}


@torch.no_grad()
def batched(model, x, device, size=512):
    model.eval()
    return torch.cat([model(part.to(device)).cpu() for part in x.split(size)])


def split_files(directory, seed):
    paths = sorted(directory.glob("*.csv"))
    if len(paths) < 3:
        raise ValueError("At least three independent trajectory CSVs are needed for three splits.")
    order = np.random.default_rng(seed).permutation(len(paths))
    paths = [paths[i] for i in order]
    ntrain = min(max(1, round(0.6 * len(paths))), len(paths) - 2)
    nval = min(max(1, round(0.2 * len(paths))), len(paths) - ntrain - 1)
    return {"train": paths[:ntrain], "val": paths[ntrain:ntrain+nval], "test": paths[ntrain+nval:]}


def base_samples(trials, stride):
    return ConcatDataset([TensorDataset(x[::stride], y[::stride]) for _, x, y in trials])


def normalize_fit(arr):
    center = arr.mean(0)
    scale = arr.std(0, unbiased=False).clamp_min(1e-6)
    return center, scale


def windows(features, stats, width):
    x = (features - stats["x_mean"]) / stats["x_scale"]
    return x.unfold(0, width, 1)  # [number of valid endpoints, 12, width]


def tcn_features(state, measured, predicted, lag):
    if lag:
        residual = measured - predicted
        history = torch.zeros_like(residual)
        history[lag:] = residual[:-lag]
        return torch.cat((state,history),1)
    return torch.cat((state,measured),1)


def residual_rows(trials, base, cfg, device):
    rows = []
    for _, state, measured in trials:
        predicted = batched(base, state, device)
        e = measured - predicted
        lo = torch.from_numpy(lowpass(e.numpy(), cfg["residual_cut_hz"], cfg["sample_hz"])
                              .copy()).float()
        rows.append((tcn_features(state, measured, predicted, cfg.get("lag",0)), torch.cat((lo, e - lo), 1)))
    return rows


def window_samples(rows, stats, width):
    datasets = []
    for x, y in rows:
        target = (y[width-1:] - stats["y_mean"]) / stats["y_scale"]
        datasets.append(TensorDataset(windows(x, stats, width), target))
    return ConcatDataset(datasets)


def reconstruct(base_u, measured, state, rc, stats, width, device):
    x = windows(tcn_features(state, measured, base_u, stats.get("lag",0)), stats, width)
    freq = batched(rc, x, device, size=128) * stats["y_scale"] + stats["y_mean"]
    lo, hi = freq.split(3, 1)
    return base_u[width-1:] + lo + hi, lo, hi


def metrics(pred, truth):
    return {axis: {"rmse": float((p - y).square().mean().sqrt()),
                   "smape_percent": float(100 * smape(p, y))}
            for axis, p, y in zip(AXES, pred.T, truth.T)}


def read_set(paths, cfg):
    trials = []
    for path in paths:
        t, state, measured = load_trial(path, cfg)
        trials.append((t, torch.from_numpy(state), torch.from_numpy(measured)))
    return trials


def init_friction_scales(model, state, effort):
    """Fit effort ~ intercept + q + sign(v_j) separately per axis, training rows only."""
    velocity = state[:, 3:6]
    features = torch.cat((torch.ones_like(state[:, :1]), state[:, :3]), dim=1)
    for j in range(3):
        speed = velocity[:, j].abs()
        moving = speed[speed > 0]
        if not len(moving):
            raise ValueError(f"{AXES[j]} has no training velocity excitation")
        design = torch.cat((features, velocity[:, j:j+1].sign()), dim=1).double()
        coefficient = torch.linalg.lstsq(design, effort[:, j].double(), driver="gelsd").solution[-1]
        model.friction.speed_scale[j] = moving.median()
        model.friction.effort_scale[j] = coefficient.abs().clamp_min(1e-6)


def train(directory, out, cfg, device, base_only=False):
    torch.manual_seed(cfg["seed"])
    if (directory / "full_rate").is_dir():
        directory = directory / "full_rate"
    groups = split_files(directory, cfg["seed"])
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Use an empty output directory to preserve earlier runs: {out}")
    report = {"split": {k: [p.name for p in v] for k, v in groups.items()}, "stages": []}
    train_trials = read_set(groups["train"], cfg)
    val_trials = read_set(groups["val"], cfg)
    train_ds, val_ds = (base_samples(t, cfg["base_stride"]) for t in (train_trials, val_trials))
    base = BasePINN.from_config(cfg).to(device)
    # Give the gravity head an effort-scale starting point for each drive (training labels only).
    with torch.no_grad():
        base.rigid.gravity.bias.copy_(torch.cat([u for _, _, u in train_trials]).median(0).values)
    state, effort = [torch.cat([part.tensors[k] for part in train_ds.datasets]) for k in (0, 1)]
    if cfg.get("scaled_friction", False):
        init_friction_scales(base, state, effort)
        report["friction_scales"] = {"speed": base.friction.speed_scale.tolist(),
                                     "effort": base.friction.effort_scale.tolist()}
    if cfg.get("huber_epochs", 0) > 0:
        scale = effort.std(dim=0, unbiased=False).clamp_min(1e-6).to(device)
        def scaled_huber(pred, target):
            return torch.nn.functional.smooth_l1_loss(pred / scale, target / scale)
        report["stages"].append(fit_stage(base, train_ds, val_ds, scaled_huber,
            cfg["huber_epochs"], cfg, device, "normalized_huber_warmup"))
    for cycle in range(1, cfg["cycles"] + 1):
        for learn_friction, label in ((True, "joint"), (False, "frozen_friction")):
            base.friction.requires_grad_(learn_friction)
            report["stages"].append(fit_stage(base, train_ds, val_ds, smape,
                cfg["max_epochs_per_stage"], cfg, device, f"{cycle}/{label}"))
    base.friction.requires_grad_(False)
    report["stages"].append(fit_stage(base, train_ds, val_ds, smape,
        cfg["max_epochs_per_stage"], cfg, device, "final_rigid"))
    base.requires_grad_(False)
    torch.save({"base": base.state_dict(), "config": cfg}, out / "base.pt")
    report["friction_AC_AF_BD"] = {k: v.detach().cpu().tolist()
                                   for k, v in base.friction.coefficients().items()}
    validation = {}
    for path, (_, x, y) in zip(groups["val"], val_trials):
        stride = cfg["base_stride"]
        y = y[::stride]
        pred = batched(base, x[::stride], device)
        validation[path.name] = metrics(pred, y)
        for j, axis in enumerate(AXES):
            validation[path.name][axis]["opposite_sign_percent"] = float(100 * (y[:, j] * pred[:, j] < 0).float().mean())
    report["base_validation_by_trial"] = validation
    if base_only:
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved base model and validation report to {out.resolve()}")
        return

    width = cfg["window"]
    train_rows = residual_rows(train_trials, base, cfg, device)
    val_rows = residual_rows(val_trials, base, cfg, device)
    xm, xs = normalize_fit(torch.cat([x for x, _ in train_rows]))
    ym, ys = normalize_fit(torch.cat([y[width-1:] for _, y in train_rows]))
    stats = dict(x_mean=xm, x_scale=xs, y_mean=ym, y_scale=ys)
    rc = ResidualTCN().to(device)
    report["stages"].append(fit_stage(rc, window_samples(train_rows, stats, width),
        window_samples(val_rows, stats, width), torch.nn.functional.mse_loss,
        cfg["tcn_epochs"], cfg, device, "residual_low_high"))
    torch.save({"base": base.state_dict(), "rc": rc.state_dict(), "stats": stats,
                "config": cfg}, out / "combined.pt")

    preds, truths, valid_preds, valid_truths, full = [], [], [], [], []
    for _, state, measured in read_set(groups["test"], cfg):
        p = batched(base, state, device)
        rec, _, _ = reconstruct(p, measured, state, rc, stats, width, device)
        preds.append(p)
        truths.append(measured)
        valid_preds.append(p[width-1:])
        valid_truths.append(measured[width-1:])
        full.append(rec)
    truth = torch.cat(valid_truths)
    report["test"] = {"base_all": metrics(torch.cat(preds), torch.cat(truths)),
                      "base_same_endpoints": metrics(torch.cat(valid_preds), truth),
                      "tcn_reconstruction_with_measured_effort": metrics(torch.cat(full), truth)}
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved checkpoints and report to {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Preprocessed dataset root or full_rate directory")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scaled-friction", action="store_true", help="Initialize Stribeck scales from training trials")
    parser.add_argument("--softplus-diagonal", action="store_true", help="Use Softplus on Cholesky diagonal")
    parser.add_argument("--huber-epochs", type=int, default=0, help="Maximum epochs of normalized Huber warmup")
    parser.add_argument("--base-only", action="store_true", help="Save base checkpoint and validation metrics after PINN fitting")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.huber_epochs < 0:
        parser.error("--huber-epochs must be nonnegative")
    cfg = config_from(args.config)
    cfg.update(scaled_friction=args.scaled_friction, softplus_diagonal=args.softplus_diagonal,
               huber_epochs=args.huber_epochs)
    train(args.data, args.out, cfg, torch.device(args.device), base_only=args.base_only)
