"""fit_rival.py: Method E, frozen code and settings, started from the RIVAL's image (tile sky removed, divided by the constant scale of scale.txt, S/N 20-200, clean frame) -> rival_e/fits. Only netmap() is exchanged."""
import sys; sys.path.insert(0, "/home/alex/noir_ml/mycode/overnight/2026-12-29_night/confirm"); from fit import *
SCALE = (1.055, 1.075)
def rivalmap(s): return np.stack([M.H.desky(np.load(HERE/f"small/rl_{s}_{b}.npy").astype(float))/k for b, k in zip(("f435w", "f555w"), SCALE)])
def use_rival(): M.netmap = rivalmap; M.FITS = HERE/"rival_e/fits"
if __name__ == "__main__":
    use_rival(); M.SET["processes"] = 3; print("frozen", frozen(), M.STAMP[:12], flush=True); [M.fit(s) for s in (0, 131, 133, 132, 134)]; print("still frozen", frozen())
