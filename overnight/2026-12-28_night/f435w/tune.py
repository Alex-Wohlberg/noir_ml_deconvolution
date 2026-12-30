from score import *
import glob; f = dict(np.load(PB/"cache/tune.npz")); N = [int(q) for q in sys.argv[1].split(",")]; keep = lambda x, y: np.any([(x >= TILES[t][1]-.5) & (x < TILES[t][1]+127.5) & (y >= TILES[t][0]-.5) & (y < TILES[t][0]+127.5) for t in N], 0)
T = truth(f); g = keep(T[0], T[1]); T = [q[g] for q in T]; v = T[2]; n = int((v < 23.71).sum()); print("true stars brighter than 23.71:", n)
for p in sorted(glob.glob(str(H/"cache/tn_*.npy"))):
    c = np.load(p); c = c[keep(c[:, 0], c[:, 1])]; r = evaluate(c, T, n=n); d = r["dm"]; a = lambda lo, hi: (v >= lo) & (v < hi)
    print(f"{Path(p).stem:26s} sources {len(c):5d} list {r['n']:5d} real {r['real']:5d} zp {r['zp']:+.3f} complete 21-22/22-23/23-23.8/22-23.8: "+" ".join(f"{comp(r, a(*b)):.3f}" for b in ((21, 22), (22, 23), (23, 23.8), (22, 23.8)))+"  scatter "+" ".join(f"{mad(d[a(*b) & np.isfinite(d)]):.3f}" for b in ((20, 21), (21, 22), (22, 23), (23, 23.8))))
