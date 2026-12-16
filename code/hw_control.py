"""Device-calibrated control for the hardware experiment (Methods, 'Hardware experiment').
Subtracts a uniform background q -> (q - a/D)_+ and renormalizes; a is chosen for each circuit
by leave-one-out over the other five circuits at 8,192 shots. Also scores the offline restorer
prediction written by offline_hw.py.
Usage: python hw_control.py HW_DIR OFFLINE_PREDICTION.npy OUT_CSV"""
import sys, numpy as np
hw, pred, outp = sys.argv[1], sys.argv[2], sys.argv[3]
p = np.load(f'{hw}/target_n6.npy'); q = np.load(f'{hw}/hw_full_n6.npy')
assert p.shape == q.shape == (6, 64), (p.shape, q.shape)
D = p.shape[1]; a = np.arange(0, 0.801, 0.01)
r = np.maximum(q[None] - a[:, None, None] / D, 0); r /= r.sum(2, keepdims=True)
v = np.abs(r - p).sum(2) / 2                         # (alpha, circuit)
k = (v.sum(1)[:, None] - v).argmin(0)                # best alpha on the other five circuits
rp = np.load(pred); assert rp.shape == p.shape
scores = np.column_stack((v[0], np.abs(rp - p).sum(1) / 2, a[k], v[k, np.arange(6)]))
np.savetxt(outp, scores, header='raw,offline_CNN,loo_alpha,loo_TV', comments='', delimiter=',')
print('mean raw, restorer, alpha, leave-one-out TV:', scores.mean(0).round(4))
