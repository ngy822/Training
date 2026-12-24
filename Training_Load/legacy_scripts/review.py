"""Reload the selected model, verify predictions, and calculate physical diagnostics."""

from experiment import *
from predict import predict
from torch.func import vmap


@torch.no_grad()
def review():
    out = Path("analysis")
    out.mkdir(exist_ok=True)
    ck = torch.load("T2/combined.pt", map_location="cpu", weights_only=True)
    base = torch.load("V4/base.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(val, ck["base"][k]) for k, val in base["base"].items())
    m = BasePINN.from_config(base["config"])
    m.load_state_dict(base["base"])
    m.eval()
    report = json.loads(Path("T2/report.json").read_text())
    results = {}
    errors = []
    speeds = []
    for group in ["train", "val", "test"]:
        rows = trials(group, 1)
        results[group] = {}
        for name, (x, y) in zip(groups[group], rows):
            vx = x[:, 3:6]
            l, g = vmap(m.rigid.factors)(x[:, :3])[1]
            mass = l @ l.mT + torch.eye(3)
            eig = torch.linalg.eigvalsh(mass)
            f = m.friction(vx)
            assert (eig > 0).all() and (f * vx >= 0).all()
            pred = train.batched(m, x, "cpu", 2048)
            d = metrics(pred, y)
            d.update(
                min_eigenvalue=float(eig.min()),
                max_eigenvalue=float(eig.max()),
                max_condition=float((eig[:, -1] / eig[:, 0]).max()),
                gravity_mean=g.mean(0).tolist(),
                friction_abs_mean=f.abs().mean(0).tolist(),
                min_friction_power=float((vx * f).sum(1).min()),
            )
            results[group][name[:8]] = d
            if group == "test":
                tmp = out / (name[:8] + "_prediction.csv")
                predict("reconstruct", Path("T2/combined.pt"), data / name, tmp)
                a = np.loadtxt(tmp, skiprows=1, delimiter=",")
                assert a.shape == (9682, 22)
                np.testing.assert_allclose(a[:, 10:13], y[118:].numpy(), atol=1e-4, rtol=1e-6)
                np.testing.assert_allclose(a[:, 7:10], pred[118:].numpy(), atol=0.003, rtol=1e-5)
                rec = torch.tensor(a[:, -3:])
                d["base_aligned"] = metrics(pred[118:], y[118:])
                d["tcn"] = metrics(rec, y[118:])
                np.testing.assert_allclose(d["tcn"]["rmse"], report[group][name[:8]]["rmse"], rtol=1e-5)
                print(name[:8], d["base_aligned"]["rmse"], d["tcn"]["rmse"], flush=True)
                errors.append(pred - y)
                speeds.append(vx)
                np.savez(
                    out / (name[:8] + ".npz"),
                    truth=y.numpy(),
                    prediction=pred.numpy(),
                    gravity=g.numpy(),
                    friction=f.numpy(),
                    velocity=vx.numpy(),
                    tcn=rec.numpy(),
                )
    e = torch.cat(errors)
    v = torch.cat(speeds).abs()
    q10 = torch.quantile(v, 0.1, dim=0)
    results["speed_decile"] = dict(
        threshold=q10.tolist(),
        low_speed_squared_error_share=(((v <= q10) * e.square()).sum(0) / e.square().sum(0)).tolist(),
    )
    results["acceptance"] = {}
    a = json.loads(Path("V4_test.json").read_text())
    for j, axis in enumerate(["AC", "AF", "BD"]):
        scores = [d["r2"][j] for d in results["test"].values()]
        b = report["test"]["pooled"]
        results["acceptance"][axis] = bool(
            a["pooled"]["r2"][j] >= 0.9
            and a["pooled"]["nrmse"][j] <= 10
            and min(scores) >= 0.80
            and b["r2"][j] >= 0.95
            and b["nrmse"][j] <= 7
            and b["rmse"][j] < report["test"]["base_same_endpoints"]["rmse"][j]
        )
    print(results["speed_decile"], results["acceptance"])
    print("condition", max(d["max_condition"] for g in groups for d in results[g].values()))
    dump(out / "checks.json", results)


if __name__ == "__main__":
    review()
