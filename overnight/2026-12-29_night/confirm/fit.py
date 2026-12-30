"""fit.py: Method E with the frozen code and settings (evidence2/method.py, imported, not copied) on the clean frame and frames 131-134 -> fits/{s}.npz.
Only where files are read and written is changed. Proof: the 18 frozen files are hashed first; the stamp (settings + code + calibration) must equal the one stored in the final look's fits; and the
clean frame, fitted anew here, must equal the final look's clean fit number by number."""
import hashlib, sys; sys.dont_write_bytecode = True; from pathlib import Path; MY = Path("/home/alex/noir_ml/mycode"); E2 = MY/"overnight/2026-12-29_night/evidence2"; HERE = MY/"overnight/2026-12-29_night/confirm"; sys.path.insert(0, str(E2))
def frozen(): return all(hashlib.sha256((MY/l.split()[1]).read_bytes()).hexdigest() == l.split()[0] for l in (E2/"FROZEN.sha256").read_text().splitlines())
assert frozen(); import numpy as np, method as M
M.SET["sets"]["confirm"] = {"frames": [131, 132, 133, 134], "observed": str(HERE)+"/frames/ast{s}_{b}.fits", "stars": str(HERE)+"/frames/ast{s}_stars.npz", "nets": [str(HERE)+"/small/sm_new_1_{s}.npy", str(HERE)+"/small/sm_base_2_{s}.npy"]}; M.FITS = HERE/"fits"
old = np.load(E2/"work/fits/0.npz"); assert str(old["stamp"]) == M.STAMP
if __name__ == "__main__":
    print("frozen files unchanged; stamp", M.STAMP[:12], "= stamp of the final look", flush=True)
    for s in (131, 133, 132, 134, 0): M.fit(s)
    new = np.load(M.FITS/"0.npz"); print("clean frame fitted anew equals the final look's fit:", {k: bool(np.array_equal(new[k], old[k], equal_nan=k != "stamp")) for k in old.files}, "| still frozen:", frozen())
