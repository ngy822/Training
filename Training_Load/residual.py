"""Train the two causal TCNs over contiguous chunks with 118 samples of left context."""

from experiment import *
from models import ResidualTCN


def fit(version, aux):
    torch.manual_seed(42)
    folder = Path(version)
    folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(folder)
    ck = torch.load(Path(sys.argv[3] if len(sys.argv)>3 else "V4")/"base.pt", weights_only=True, map_location="cpu")
    params = ck["config"]
    params.update(
        tcn_epochs=60, tcn_lr=0.001, tcn_patience=10, auxiliary_weight=aux, chunk_size=384, chunk_batch=8
    )
    params["lag"] = int(sys.argv[4]) if len(sys.argv)>4 else 0
    base = BasePINN.from_config(params)
    base.load_state_dict(ck["base"])
    base.requires_grad_(False)
    net = ResidualTCN()
    start = params["window"] - 1

    def prepare(group):
        rows = trials(group, 1)
        return train.residual_rows([(None, x, y) for x, y in rows], base, params, "cpu")

    rows = prepare("train")
    xm, xs = train.normalize_fit(torch.cat([x for x, y in rows]))
    ym, ys = train.normalize_fit(torch.cat([y[start:] for x, y in rows]))
    stats = dict(lag=params["lag"], x_mean=xm, x_scale=xs, y_mean=ym, y_scale=ys)

    def tensors(rows):
        x, y = map(torch.stack, zip(*rows))
        return ((x - xm) / xs).transpose(1, 2).contiguous(), (y[:, start:] - ym) / ys

    x, y = tensors(rows)
    vx, vy = tensors(prepare("val"))

    def forward(z):
        return torch.cat([net.low(z), net.high(z)], 1).transpose(1, 2)[:, start:]

    def loss(pred, target):
        e = pred - target
        term = e.square().mean()
        if aux:
            a, b = (e * ys).chunk(2, dim=-1)
            term = term + aux * ((a + b) / ys[:3].hypot(ys[3:])).square().mean()
        return term

    opt = torch.optim.Adam(net.parameters(), lr=params["tcn_lr"])
    history = []
    best = float("inf")
    size = params["chunk_size"]
    n = y.size(1)
    chunks = [(i, j) for i in range(len(x)) for j in range(0, n, size)]
    for epoch in range(1, params["tcn_epochs"] + 1):
        total = 0
        order = torch.randperm(len(chunks))
        for indices in order.split(params["chunk_batch"]):
            parts = [chunks[i] for i in indices.tolist()]
            # Last chunk is left-aligned at the end, counting each endpoint just once.
            xx = torch.stack(
                [x[i, :, min(j, n - size) : min(j, n - size) + size + start] for i, j in parts]
            )
            yy = torch.stack([y[i, min(j, n - size) : min(j, n - size) + size] for i, j in parts])
            mask = torch.stack([torch.arange(size) >= max(0, j + size - n) for i, j in parts])
            opt.zero_grad(set_to_none=True)
            value = loss(forward(xx)[mask], yy[mask])
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            total += float(value.detach()) * int(mask.sum())
        with torch.no_grad():
            val = forward(vx)
            err = float(loss(val, vy))
            raw = (val - vy) * ys
            rmse = (raw[:, :, :3] + raw[:, :, 3:]).square().mean((0, 1)).sqrt().tolist()
            history.append(
                dict(
                    epoch=epoch,
                    train=total / (n * len(x)),
                    val=err,
                    rmse=rmse,
                    gradient_norm=float(norm),
                )
            )
        if err < best - 1e-5:
            best = err
            best_epoch = epoch
            saved = copy.deepcopy(net.state_dict())
        if epoch % 5 == 0:
            print(epoch, err, rmse, flush=True)
        if epoch - best_epoch >= params["tcn_patience"]:
            break
    net.load_state_dict(saved)
    torch.save({**ck, "rc": saved, "stats": stats}, folder / "combined.pt")
    report = dict(config=params, split=groups, history=history, best_epoch=best_epoch)
    for group in ("val",):
        results = {}
        preds = []
        targets = []
        baseline = []
        for name, (xx, yy) in zip(groups[group], trials(group, 1)):
            with torch.no_grad():
                p = train.batched(base, xx, "cpu", 2048)
                z = ((train.tcn_features(xx, yy, p, params["lag"]) - xm) / xs).T.contiguous()[None]
                low, high = (forward(z)[0] * ys + ym).chunk(2, 1)
                rec = p[start:] + low + high
                check = net(train.windows(train.tcn_features(xx, yy, p, params["lag"]), stats, start + 1)[::200]) * ys + ym
                torch.testing.assert_close(
                    check, torch.cat((low, high), 1)[::200], atol=0.003, rtol=1e-4
                )
                results[name[:8]] = metrics(rec, yy[start:])
                preds.append(rec)
                targets.append(yy[start:])
                baseline.append(p[start:])
                print(
                    group,
                    name[:8],
                    np.round(results[name[:8]]["rmse"], 2),
                    np.round(results[name[:8]]["r2"], 4),
                )
        results["pooled"] = metrics(torch.cat(preds), torch.cat(targets))
        results["base_same_endpoints"] = metrics(torch.cat(baseline), torch.cat(targets))
        print(group, "pooled", results["pooled"])
        report[group] = results
    dump(folder / "report.json", report)


if __name__ == "__main__":
    fit(sys.argv[1], float(sys.argv[2]))
