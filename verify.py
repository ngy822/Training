"""Run independent equation checks and a short synthetic end-to-end CPU test."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch

from models import BasePINN, ResidualTCN
from predict import predict
from signals import AXES, STATE, config_from, load_trial, read_columns
from train import train


def check_equations():
    torch.manual_seed(11)
    base = BasePINN().double()
    q = torch.tensor([0.3, 1.8, 1.25], dtype=torch.double)
    v = torch.tensor([0.13, -0.28, 0.037], dtype=torch.double)
    a = torch.tensor([0.22, 0.46, -0.17], dtype=torch.double)

    def mass(q):
        L, _ = base.rigid.factors(q)
        return L @ L.T

    eps = 1e-6
    assert torch.linalg.eigvalsh(mass(q)).min() > 0
    # Independent Euler-Lagrange reference: central differences of momentum and energy.
    dmomentum = (mass(q + eps*v) @ (v + eps*a) - mass(q - eps*v) @ (v - eps*a)) / (2*eps)
    grad_t = torch.stack([v @ (mass(q + eps*e) - mass(q - eps*e)) @ v / (4*eps)
                          for e in torch.eye(3, dtype=q.dtype)])
    _, (_, g) = base.rigid.factors(q)
    actual = base.rigid(q[None], v[None], a[None])[0]
    torch.testing.assert_close(actual, dmomentum - grad_t + g, rtol=1e-7, atol=1e-8)
    p = base.friction.coefficients()
    lam = torch.exp(-(v.abs()/p["vs"]).pow(p["ds"]))
    expected = v.sign()*(lam*p["fs"] + (1-lam)*p["fc"] + p["fv"]*v.abs().pow(p["a"]))
    torch.testing.assert_close(base.friction(v), expected)
    torch.testing.assert_close(base.friction(-v), -expected)
    zero = torch.zeros_like(v)
    torch.testing.assert_close(base.friction(zero), zero)
    (actual.sum() + base.friction(v).sum() + base.friction(zero).sum()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in base.parameters())

    rc = ResidualTCN().eval()
    x = torch.randn(2, 12, 150)
    y = x.clone()
    y[:, :, 125:] += 10.
    for branch in (rc.low, rc.high):
        torch.testing.assert_close(branch(x)[:, :, :125], branch(y)[:, :, :125])
        torch.testing.assert_close(branch(x)[:, :, 118], branch(x[:, :, :119])[:, :, -1])
    print("Passed: Euler-Lagrange finite differences, positive inertia, Stribeck, gradients, causal TCN.")


def check_pipeline(root):
    cfg = json.loads(Path(__file__).with_name("config.json").read_text())
    cfg.update(cycles=1, max_epochs_per_stage=1, tcn_epochs=1, batch_size=32)
    path = root / "settings.json"
    path.write_text(json.dumps(cfg))
    cfg = config_from(path)
    data = root / "trials"
    data.mkdir()
    t = np.arange(300) / cfg["sample_hz"]
    for i in range(5):
        w = 2*np.pi*np.array([1., 1.5, 2.])
        phase = t[:, None]*w + i/3
        amp = np.array([0.08, 0.04, 0.015])
        q = np.array([0.5, 2.1, 1.2]) + amp*np.sin(phase)
        v, a = amp*w*np.cos(phase), -amp*w*w*np.sin(phase)
        u = a*np.array([2,1,8]) + 0.2*v + np.cos(q)*[3.,2.,40.]
        np.savetxt(data / f"{i}.csv", np.column_stack((t, q, v, a, u)), delimiter=",",
                   header=",".join(["time_s", *STATE, *AXES]), comments="")
    _, recovered, effort = load_trial(data / "4.csv", cfg)
    np.testing.assert_array_equal(recovered, np.column_stack((q, v, a)).astype("float32"))
    np.testing.assert_array_equal(effort, u.astype("float32"))
    train(data, root / "run", cfg, torch.device("cpu"))
    run = root / "run"
    report = json.loads((run / "report.json").read_text())
    assert len(set(sum(report["split"].values(), []))) == 5
    test = data / report["split"]["test"][0]
    t, states, measured = load_trial(test, cfg)
    direct = root / "direct.csv"
    reference = states[:, 6:9]*[2.,1.,8.] + np.cos(states[:, :3])*[3.,2.,40.]
    np.savetxt(direct, np.column_stack((t, states, reference)), delimiter=",",
               header=",".join(["time_s", *STATE, *["ref_"+k for k in AXES]]), comments="")
    comparison = predict("base", run/"base.pt", direct, root/"base.csv", reference=True)
    diff = read_columns(root/"base.csv", ["rigid_minus_reference_"+k for k in AXES])
    np.testing.assert_allclose(np.sqrt((diff**2).mean(0)), [comparison[k]["rmse"] for k in AXES],
                               rtol=1e-5)
    predict("reconstruct", run/"combined.pt", test, root/"rc.csv")
    base = read_columns(root/"base.csv", ["base_"+k for k in AXES])
    rec = read_columns(root/"rc.csv", ["reconstructed_"+k for k in AXES])
    start = cfg["window"] - 1
    np.testing.assert_allclose(base[start:], read_columns(root/"rc.csv", ["base_"+k for k in AXES]),
                               rtol=1e-6, atol=1e-6)
    calculated = np.sqrt(((rec-measured[start:])**2).mean(0))
    saved = report["test"]["tcn_reconstruction_with_measured_effort"]
    np.testing.assert_allclose(calculated, [saved[k]["rmse"] for k in AXES], rtol=1e-5)
    print("Passed: SI state and signed effort passthrough, training stages, separate trials, checkpoint reload, inference and reported RMSE.")


if __name__ == "__main__":
    torch.set_num_threads(2)
    check_equations()
    with TemporaryDirectory() as tmp:
        check_pipeline(Path(tmp))
