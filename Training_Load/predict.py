"""Independent inverse prediction or offline measured-effort reconstruction."""
import argparse
import json
import os
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch

from models import BasePINN, ResidualTCN
from signals import AXES, STATE, load_trial, read_columns
from train import metrics, reconstruct


@torch.no_grad()
def predict(mode, checkpoint, source, output, reference=False):
    # Load only locally trusted model files. All checkpoints contain plain tensors and settings.
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    base = BasePINN.from_config(ck["config"]).eval()
    base.load_state_dict(ck["base"])
    if mode == "base":
        arr = read_columns(source, ["time_s", *STATE])
        t = arr[:, 0]
        x = torch.from_numpy(arr[:, 1:].astype("float32"))
    else:
        if "rc" not in ck:
            raise ValueError("Reconstruction requires combined.pt")
        t, states, measurements = load_trial(source, ck["config"])
        x, measured = torch.from_numpy(states), torch.from_numpy(measurements)
    rigid = torch.cat([base.rigid(*part.split(3, dim=1)) for part in x.split(512)])
    fri = base.friction(x[:, 3:6])
    if hasattr(base,"terms"):
        rigid,fri = [torch.cat(z) for z in zip(*(base.terms(part) for part in x.split(512)))]
    total = rigid + fri
    values = {"rigid": rigid, "friction": fri, "base": total}
    if mode == "reconstruct":
        rc = ResidualTCN().eval()
        rc.load_state_dict(ck["rc"])
        width = ck["config"]["window"]
        rec, lo, hi = reconstruct(total, measured, x, rc, ck["stats"], width, "cpu")
        t = t[width-1:]
        values = {k: v[width-1:] for k, v in values.items()}
        values.update(measured=measured[width-1:], residual_low=lo, residual_high=hi,
                      reconstructed=rec)
    comparison = None
    if reference:
        if mode != "base":
            raise ValueError("Supply rigid-body references with the SI trajectory in base mode.")
        ref = torch.tensor(read_columns(source, ["ref_" + k for k in AXES]), dtype=x.dtype)
        values.update(reference=ref, rigid_minus_reference=rigid - ref)
        comparison = metrics(rigid, ref)
    cols = ["time_s"] + [f"{part}_{axis}" for part in values for axis in AXES]
    with Path(output).open("x", encoding="utf-8", newline="") as f:
        np.savetxt(f, np.column_stack([t, *values.values()]), delimiter=",",
                   header=",".join(cols), comments="", fmt="%.10g")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["base", "reconstruct"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", action="store_true", help="Compare rigid output to paper/CAD reference columns")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    comparison = predict(args.mode, args.checkpoint, args.csv, args.out, args.reference)
    if comparison is not None:
        print(json.dumps(comparison, indent=2))
