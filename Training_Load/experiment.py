"""Reproduce the scaled PINN comparisons using the frozen trajectory split."""

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import sys, json, copy
from pathlib import Path
import torch
import numpy as np
import train
from models import BasePINN
from signals import load_trial

torch.set_num_threads(2)
project = Path(__file__).resolve().parent
data = project / "processed/full_rate"
groups = json.loads((project / "split.json").read_text())
cfg = json.loads(Path(__file__).with_name("config.json").read_text())


def trials(group, stride=5):
    rows = []
    for name in groups[group]:
        t, x, y = load_trial(data / name, cfg)
        rows.append((torch.from_numpy(x[::stride].copy()), torch.from_numpy(y[::stride].copy())))
    return rows


def stack(rows):
    return tuple(torch.cat(col) for col in zip(*rows))


def metrics(p, y):
    p, y = p.double(), y.double()
    e = p - y
    rmse = e.square().mean(0).sqrt()
    return dict(
        rmse=rmse.tolist(),
        r2=(1 - e.square().sum(0) / ((y - y.mean(0)) ** 2).sum(0)).tolist(),
        nrmse=(100 * rmse / (y.amax(0) - y.amin(0))).tolist(),
        mae=e.abs().mean(0).tolist(),
        bias=e.mean(0).tolist(),
        peak=e.abs().amax(0).tolist(),
        opposite=(100 * (p * y < 0).double().mean(0)).tolist(),
        smape=(200 * e.abs() / (p.abs() + y.abs()).clamp_min(1e-8)).mean(0).tolist(),
    )


def dump(file, obj):
    file.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def run(version):
    torch.manual_seed(42)
    if version not in ("V1", "V2", "V3", "V4", "V5"):
        raise ValueError("Use V1, V2, V3 or V4")
    folder = Path(version)
    folder.mkdir()
    x, y = stack(trials("train"))
    vx, vy = stack(trials("val"))
    cfg.pop("inertia_floor", None)
    cfg.update(
        scaled_friction=True,
        softplus_diagonal=version != "V1",
        batch_size=1024,
        lr=0.003,
        cycles=2,
        patience=7,
        max_epochs_per_stage=38,
        huber_epochs=18 if version in ("V3", "V4") else 0,
    )
    if version in ("V4","V5"):
        cfg["inertia_floor"] = [1.0, 1.0, 1.0]
    if version=="V5":
        cfg.update(load_model=True,payload_kg=70.,lr=.0015,patience=14)
    m = BasePINN.from_config(cfg)
    train.init_friction_scales(m, x, y)
    with torch.no_grad():
        m.rigid.gravity.bias.copy_(y.median(0).values)
    if version=="V5":
        old=torch.load("unloaded/base.pt",weights_only=True)["base"]
        m.rigid.load_state_dict({k[6:]:v for k,v in old.items() if k.startswith("rigid.")})
        with torch.no_grad():
            # Estimate effective horizontal lever with a sinusoidal AF basis.
            u=x[:,1]
            design=torch.stack([u.cos(),u.sin(),x[:,4].sign(),x[:,4]],1).double()
            m.arm.copy_(torch.linalg.lstsq(design,(y[:,1]-m.rigid(*x.chunk(3,1))[:,1]).double()).solution[:2]/686.7)
    report = dict(split=groups, config=cfg, history=[], stages=[])

    def fit(stage, n, freeze=False):
        m.friction.requires_grad_(not freeze)
        opt = torch.optim.Adam(
            [p for p in m.parameters() if p.requires_grad], lr=cfg["lr"] * (0.3 if freeze else 1)
        )

        def loss(p, t):
            if stage == "huber":
                return torch.nn.functional.smooth_l1_loss((p - t) / scale, torch.zeros_like(t))
            if version=="V5":
                return ((p-t)/scale).square().mean()
            return train.smape(p, t)

        scale = y.std(0)
        with torch.no_grad():
            best = loss(m(vx), vy).item()
        checkpoint = copy.deepcopy(m.state_dict())
        best_epoch = 0
        for epoch in range(1, n + 1):
            total = 0
            for idx in torch.randperm(len(x)).split(cfg["batch_size"]):
                opt.zero_grad(set_to_none=True)
                value = loss(m(x[idx]), y[idx])
                value.backward()
                norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 10, error_if_nonfinite=True)
                opt.step()
                total += value.item() * len(idx)
            with torch.no_grad():
                pred = m(vx)
                score = loss(pred, vy).item()
                report["history"].append(
                    dict(
                        stage=stage,
                        epoch=epoch,
                        train=total / len(x),
                        val=score,
                        gradient_norm=float(norm),
                        metrics=metrics(pred, vy),
                    )
                )
            if score < best - 1e-5:
                best, best_epoch, checkpoint = score, epoch, copy.deepcopy(m.state_dict())
            if epoch - best_epoch >= cfg["patience"]:
                break
        m.load_state_dict(checkpoint)
        report["stages"].append([stage, epoch, best_epoch, best])
        print(stage, epoch, best_epoch, best, flush=True)

    if cfg["huber_epochs"]:
        fit("huber", cfg["huber_epochs"])
    for i in range(cfg["cycles"]):
        fit(f"joint{i+1}", cfg["max_epochs_per_stage"])
        fit(f"frozen{i+1}", cfg["max_epochs_per_stage"], True)
    fit("final", cfg["max_epochs_per_stage"], True)
    with torch.no_grad():
        report["validation"] = metrics(m(vx), vy)
        report["training"] = metrics(train.batched(m, x, "cpu"), y)
        report["coefficients"] = {k: v.tolist() for k, v in m.friction.coefficients().items()}
        print(version, report["validation"], flush=True)
    dump(folder / "report.json", report)
    torch.save(dict(base=m.state_dict(), config=cfg), folder / "base.pt")


if __name__ == "__main__":
    for version in sys.argv[1:]:
        run(version)
