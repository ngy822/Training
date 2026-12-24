import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
    }
)
p = Path("analysis")


def save(fig, name):
    fig.savefig(p / (name + ".png"), dpi=140, facecolor="white")
    plt.close(fig)


def load(v):
    return json.loads(Path(v + "/report.json").read_text())


blue = "#155597"
gold = "#c95213"
teal = "#007b68"
gray = "#3b4756"
names = ["AC  (N·m)", "AF  (N·m)", "BD  (N)"]
for trial in ["02", "09", "11"]:
    a = np.load(p / f"trial_{trial}.npz")
    t = np.arange(9800) / 1000 + 0.1
    fig, axs = plt.subplots(3, 2, figsize=(13, 8.5), layout="constrained", sharex=True)
    for j in range(3):
        q = a["truth"][:, j]
        b = a["prediction"][:, j]
        r = a["tcn"][:, j]
        for ax in axs[j]:
            ax.set_ylabel(names[j])
        axs[j, 0].plot(t, q, color=gray, lw=1.5, label="驱动反馈")
        axs[j, 0].plot(t, b, color=gold, lw=1, label="基础 PINN")
        axs[j, 0].plot(t[118:], r, color=teal, lw=0.8, label="TCN 重构")
        axs[j, 1].plot(t, b - q, color=gold, lw=0.9, label="基础误差")
        axs[j, 1].plot(t[118:], r - q[118:], color=teal, lw=0.8, label="重构误差")
    for ax in axs[0]:
        ax.legend(ncol=3, fontsize=8, loc="upper right")
    for ax in axs[2]:
        ax.set_xlabel("时间 (s)")
    fig.suptitle(f"测试轨迹 {trial}     |     左侧为驱动力，右侧为估计值减去驱动反馈", fontsize=14)
    save(fig, "test_" + trial)
fig, axs = plt.subplots(3, 2, figsize=(13, 8), layout="constrained")
for j in range(3):
    for trial, c in zip(["02", "09", "11"], [blue, teal, gold]):
        a = np.load(p / f"trial_{trial}.npz")
        axs[j, 0].scatter(
            a["velocity"][::8, j], a["friction"][::8, j], color=c, s=2, alpha=0.55, label=trial
        )
    for k, c, label in [("gravity", teal, "重力分支"), ("friction", gold, "摩擦项")]:
        axs[j, 1].plot(t, a[k][:, j], color=c, lw=1.2, label=label)
    axs[j, 1].plot(t, a["prediction"][:, j] - a["friction"][:, j], color=blue, lw=0.85, label="刚体合计")
    for ax in axs[j]:
        ax.set_ylabel(names[j])
    axs[j, 0].set_xlabel("速度 (rad/s)" if j != 2 else "速度 (m/s)")
    axs[j, 1].set_xlabel("时间 (s)")
axs[0, 1].legend(ncol=3, fontsize=8)
fig.suptitle("左侧为三条测试轨迹的拟合摩擦曲线，右侧为轨迹 11 的分支输出")
save(fig, "branches")
fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), layout="constrained")
for ax, v in zip(axs.flat, ["V1", "V2", "V3", "V4", "T1", "T2"]):
    r = load(v)
    h = r["history"]
    for k, c, l in [("train", blue, "训练"), ("val", gold, "验证")]:
        ax.plot(range(1, len(h) + 1), [a[k] for a in h], color=c, lw=1.25, label=l)
    if v.startswith("V"):
        for i in range(1, len(h)):
            if h[i]["stage"] != h[i - 1]["stage"]:
                ax.axvline(i + 0.5, color=gray, alpha=0.45, ls="--", lw=0.8)
    else:
        ax.axvline(r["best_epoch"], color=teal, ls="--")
    ax.set_title(
        v
        + "  "
        + ("Huber / SMAPE" if v in ("V3", "V4") else "SMAPE" if v.startswith("V") else "标准化残差损失")
    )
    ax.set_xlabel("累计训练轮数")
    ax.legend(fontsize=8)
fig.suptitle("训练与验证损失   |   基础模型虚线为阶段切换，TCN 虚线为选用轮次")
save(fig, "loss")
