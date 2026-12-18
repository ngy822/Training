"""Check physical-coordinate anchors and derivatives against an analytic signal."""
import numpy as np
import preprocess_torque as prep

t = np.arange(10000) / 1000
x = np.zeros((10000, 10))
x[:, 0] = t
amplitudes = np.array([4.5, 8.5, 8.5])
x[:, 1:4] = [45, -40, 300] + np.sin(np.pi * t)[:, None] * amplitudes
x[:, 7:10] = [100, 20, 300]
data, _, _, _ = prep.process(x)
retained_time = t[100:-100]
velocity = np.cos(np.pi * retained_time)[:, None] * np.pi * amplitudes * prep.SCALE
acceleration = -np.sin(np.pi * retained_time)[:, None] * np.pi**2 * amplitudes * prep.SCALE
for actual, expected in [(data[:, 4:7], velocity), (data[:, 7:10], acceleration)]:
    relative_rms_error = np.sqrt(np.mean((actual - expected)**2, axis=0) / np.mean(expected**2, axis=0))
    assert (relative_rms_error < 1e-4).all(), relative_rms_error
assert np.allclose(data[:, 10:13], [-100, -20, 300])
assert np.allclose(np.array([21.5, -1, 300]) * prep.SCALE + prep.OFFSET, [np.pi / 2, 0, 1.31])
assert data.shape == (9800, 13) and data[::5].shape == (1960, 13)
print("PASS coordinate anchors, effort transformations, analytic derivatives and sample counts")
