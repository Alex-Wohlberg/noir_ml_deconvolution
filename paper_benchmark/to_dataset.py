"""to_dataset.py: the benchmark field and the reconstructions in the project's dataset format, so the existing evaluation scripts can run on them unchanged"""
from common import *
import csv, glob, json, torch; from red_pnp_deconvolve import TorchNorm; from starfield import NORM
D = H/"cache/dataset"; D.mkdir(exist_ok=True); n = dict(observed=dict(NORM[1]["observed"]), ideal=dict(NORM[1]["ideal"])); (D/"norm.json").write_text(json.dumps(n)); cut = lambda a: np.stack([a[i:i+128, j:j+128] for i, j in TILES])[:, None].astype(np.float64)
for k, a in (("observed", F["obs"][1]), ("ideal", F["ideal"][1])):
    N = TorchNorm(n[k]); z = N.forward(torch.from_numpy(cut(a))).numpy().astype(np.float32); [np.save(D/f"{s}_{k}.npy", z if s == "val" else z[:1]) for s in ("val", "train")]
    b = N.inverse(torch.from_numpy(z).double()).numpy(); print(k, "largest round-trip error / largest value", abs(b-cut(a)).max()/a.max())
w = csv.writer(open(D/"manifest.csv", "w", newline="")); w.writerow(["split", "index", "corner_y", "corner_x"]); [w.writerow(["val", q, i, j]) for q, (i, j) in enumerate(TILES)]
np.save(D/"ours.npy", np.mean([np.load(r).reshape(-1, 128, 128) for r in sorted(glob.glob(str(H/"cache/ours_sim_?.npy")))], 0)[:, None]); np.save(D/"rival.npy", cut(np.load(H/"cache/rival.npy")))
im = np.zeros((P, P)); c = np.load(H/"cache/psffit.npy"); i, j = [np.clip(np.rint(c[:, q]).astype(int), 0, P-1) for q in (1, 0)]; np.add.at(im, (i, j), c[:, 2]); np.save(D/"psffit.npy", cut(im))      # each fitted star as one bright pixel
f = open(D/"truth.out", "w"); f.write("X Y I J H K mass\n"); [f.write(f"{x:.2f} {y:.2f} {v:.4f} {v:.4f} {v:.4f} {v:.4f} 1\n") for x, y, v in zip(F["x"], F["y"], F["v"])]; f.close(); print("stars in list", len(F["x"]))
from benchmark_eval import sky_stats; s = [sky_stats(t[0]) for t in cut(F["ideal"][1])]; m = np.median(s, 0); print("truth sky, sigma", m, "3 sigma cut in magnitudes", ZP-2.5*np.log10(m[0]+3*m[1]), "; 5 sigma of the observed noise is 23.77")
