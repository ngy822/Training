from experiment import *
from torch.func import vmap


@torch.no_grad()
def assess(version, group):
    folder = project / "runs/torque_01" if version == "V0" else Path(version)
    ck = torch.load(folder / "base.pt", weights_only=True, map_location="cpu")
    m = BasePINN.from_config(ck["config"])
    m.load_state_dict(ck["base"])
    m.eval()
    preds = []
    truths = []
    result = {}
    lower = []
    for name, (x, y) in zip(groups[group], trials(group, 1)):
        pred = train.batched(m, x, "cpu", size=2048)
        fri = m.friction(x[:, 3:6])
        l = vmap(m.rigid.factors)(x[:, :3])[0]
        lower.append(l)
        assert (fri * x[:, 3:6] >= -1e-6).all()
        score = metrics(pred, y)
        result[name[:8]] = score
        print(
            version,
            name[:8],
            np.round(score["r2"], 4),
            np.round(score["nrmse"], 2),
            "bias",
            np.round(score["bias"], 2),
        )
        preds.append(pred)
        truths.append(y)
    score = metrics(torch.cat(preds), torch.cat(truths))
    l = torch.cat(lower).double()
    d = l.diagonal(dim1=1, dim2=2)
    mass = l @ l.mT
    mass += torch.diag(mass.new_tensor(ck["config"].get("inertia_floor", [0.0, 0.0, 0.0])))
    eig = torch.linalg.eigvalsh(mass)
    print(
        "all",
        np.round(score["r2"], 4),
        np.round(score["nrmse"], 3),
        "min diag",
        d.amin(0),
        "eig min",
        eig.min().item(),
    )
    result.update(
        pooled=score,
        min_diag=d.amin(0).tolist(),
        min_eig=eig.min().item(),
        max_condition=str(float(torch.linalg.cond(mass).max())),
    )
    dump(Path(version + "_" + group + ".json"), result)


if __name__ == "__main__":
    for version in sys.argv[1:]:
        assess(version, "val")
        assess(version, "test")
