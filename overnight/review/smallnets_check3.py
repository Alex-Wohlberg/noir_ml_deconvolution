"""Calibration of `cat` on simulated sky with the chance level shown (true stars moved by a few px)."""
import sys, numpy as np
sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/review")
import smallnets_check as K, lists as L
from scipy.spatial import cKDTree
t = np.load(K.O+"sim_test.npz"); c, dup = L.dedupe(L.claims(np.load(K.O+"cache/cat_test_4000.npy"))); p = t["p"]; f = t["f"][:, 1]; print("duplicates merged", dup)
for cut in (1.2, 1.5, 2.5):
    q = p[f > cut]; a = cKDTree(q).query(c["p"])[0] < 1.5; b = np.mean([cKDTree((q+s) % 1024).query(c["p"])[0] < 1.5 for s in ([7, 5], [-9, 4], [5, -11])], 0); print(f"true stars above S/N {cut}: {len(q)}")
    print("   says / star within 1.5 px / same after moving the true stars:", "  ".join(f"{c['prob'][g].mean():.2f}/{a[g].mean():.2f}/{b[g].mean():.2f}" for lo in np.arange(0, 1, .2) for g in [(c["prob"] >= lo) & (c["prob"] < lo+.2+1e-6)]))
