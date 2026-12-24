"""Offline preprocessing for the LNG AC/AF/BD torque-feedback recordings.

Requires numpy, scipy. No PLC communication or training occurs.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

FS = 1000
CUTOFF = 50
TRIM = 100
SCALE = np.array([-np.pi / 180, -np.pi / 180, .001])
OFFSET = np.array([111.5 * np.pi / 180, -np.pi / 180, 1.010])
# Assumes positive drive effort corresponds to positive encoder motion.
EFFORT_SIGN = np.array([-1., -1., 1.])
RAW = ["time_s", "pos_AC", "pos_AF", "pos_BD", "torque_AC", "torque_AF",
       "torque_BD", "equiv_torque_AC_Nm", "equiv_torque_AF_Nm", "equiv_force_BD_N"]
HEADER = ["time_s", "q_AC_rad", "q_AF_rad", "L_BD_m", "v_AC_rad_s", "v_AF_rad_s",
          "v_BD_m_s", "a_AC_rad_s2", "a_AF_rad_s2", "a_BD_m_s2",
          "T_AC_Nm", "T_AF_Nm", "F_BD_N"]


def read_trial(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
        if len(header) != len(set(header)) or set(RAW) - set(header):
            raise ValueError(f"{path.name}: missing or duplicate columns")
        x = np.loadtxt(stream, delimiter=",", usecols=[header.index(n) for n in RAW], ndmin=2)
    if x.shape != (10000, 10) or not np.isfinite(x).all():
        raise ValueError(f"{path.name}: expected 10000 finite samples")
    if not np.allclose(np.diff(x[:, 0]), 1 / FS, rtol=0, atol=1e-9):
        raise ValueError(f"{path.name}: nonuniform timestamps")
    expected = x[:, 4:7] * [92, 19.12, .0239 * 2 * np.pi / .0025]
    if not np.allclose(expected, x[:, 7:10], rtol=1e-10, atol=1e-8):
        raise ValueError(f"{path.name}: effort conversion mismatch")
    return x


def process(x):
    sos = butter(5, CUTOFF, fs=FS, output="sos")
    q_raw = x[:, 1:4] * SCALE + OFFSET
    effort_raw = x[:, 7:10] * EFFORT_SIGN
    q = sosfiltfilt(sos, q_raw, axis=0)
    effort = sosfiltfilt(sos, effort_raw, axis=0)
    v = np.gradient(q, 1 / FS, axis=0, edge_order=2)
    a = np.gradient(v, 1 / FS, axis=0, edge_order=2)
    data = np.column_stack((x[:, 0], q, v, a, effort))[TRIM:-TRIM]
    if not np.isfinite(data).all() or (data[:, 3] <= 0).any():
        raise ValueError("Invalid processed values or nonpositive BD pin-to-pin length")
    return data, q_raw, effort_raw, a


def save_csv(path, data):
    np.savetxt(path, data, delimiter=",", header=",".join(HEADER), comments="", fmt="%.12g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.input.glob("trial_*.csv"))
    ids = [int(p.stem.split("_")[1]) for p in files]
    if sorted(ids) != list(range(1, 13)):
        raise ValueError("Expected exactly one file for each trial 01 through 12")
    # Validate every source before writing any processed results.
    recordings = [read_trial(path) for path in files]
    args.output.mkdir(parents=True, exist_ok=False)
    for folder in ["full_rate", "base_200Hz"]:
        (args.output / folder).mkdir()
    summary = {"settings": {"sample_hz": FS, "filter_order": 5, "filter_hz": CUTOFF,
        "filter_method": "sosfiltfilt", "derivative": "second-order central differences",
        "trim_each_end_samples": TRIM, "base_stride": 5, "position_scale": SCALE.tolist(),
        "position_offset": OFFSET.tolist(), "effort_sign": EFFORT_SIGN.tolist(),
        "time_origin": "original CSV, retained samples 0.100 to 9.899 s",
        "efficiency_convention": 1.0,
        "effort_sign_status": "Assumes positive drive feedback aligns with positive encoder motion",
        "fixed_payload": True, "free_space_assumed": True,
        "note": "50 Hz baseline retained. No outlier deletion or delay shift. No TCN residuals yet."},
        "trials": []}
    for path, x in zip(files, recordings):
        data, q_raw, effort_raw, acc = process(x)
        stem = path.stem
        save_csv(args.output / "full_rate" / (stem + ".csv"), data)
        save_csv(args.output / "base_200Hz" / (stem + ".csv"), data[::5])
        row = {"source": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "raw_rows": len(x), "full_rate_rows": len(data), "base_rows": len(data[::5]),
            "encoder_center": x[:, 1:4].mean(0).tolist(),
            "encoder_min": x[:, 1:4].min(0).tolist(), "encoder_max": x[:, 1:4].max(0).tolist(),
            "max_abs_acc_before_trim_SI": abs(acc).max(0).tolist(),
            "max_abs_acc_after_trim_SI": abs(data[:, 7:10]).max(0).tolist()}
        summary["trials"].append(row)
        print(f"{stem}: 10000 -> {len(data)} full-rate / {len(data[::5])} base samples", flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Finished: {args.output.resolve()}")


if __name__ == "__main__":
    main()