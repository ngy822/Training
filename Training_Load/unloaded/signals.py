"""Read preprocessed SI trajectories with signed generalized efforts."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

STATE = ["q_AC_rad", "q_AF_rad", "L_BD_m", "v_AC_rad_s", "v_AF_rad_s", "v_BD_m_s",
         "a_AC_rad_s2", "a_AF_rad_s2", "a_BD_m_s2"]
AXES = ["T_AC_Nm", "T_AF_Nm", "F_BD_N"]


def read_columns(path, names):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
        if len(set(header)) != len(header) or set(names) - set(header):
            raise ValueError(f"{path}: expected unique headers including {names}, got {header}")
        arr = np.loadtxt(f, delimiter=",", usecols=[header.index(n) for n in names], ndmin=2)
    if not len(arr) or not np.isfinite(arr).all():
        raise ValueError(f"{path}: empty data or non-finite values")
    return arr


def config_from(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    for key in ("base_stride", "window", "cycles", "max_epochs_per_stage", "patience",
                "tcn_epochs", "batch_size"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 < cfg["residual_cut_hz"] < cfg["filter_hz"] < cfg["sample_hz"] / 2:
        raise ValueError("Require 0 < residual_cut_hz < filter_hz < sample_hz / 2.")
    if cfg["filter_hz"] > cfg["sample_hz"] / (2 * cfg["base_stride"]):
        raise ValueError("base_stride creates a Nyquist limit below the signal cutoff.")
    return cfg


def lowpass(data, hz, fs):
    sos = butter(5, hz, fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=0)


def load_trial(path, cfg):
    values = read_columns(path, ["time_s", *STATE, *AXES])
    t = values[:, 0]
    fs = cfg["sample_hz"]
    if len(t) < max(20, cfg["window"]):
        raise ValueError(f"{path}: trial too short for a residual filter or window")
    if not np.allclose(np.diff(t), 1 / fs, atol=0.02 / fs, rtol=0):
        raise ValueError(f"{path}: expected full_rate input sampled at {fs} Hz")
    if np.any(values[:, 3] <= 0):
        raise ValueError(f"{path}: L_BD_m must be positive")
    return t, values[:, 1:10].astype("float32"), values[:, 10:13].astype("float32")
