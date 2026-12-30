"""does the laptop's short solve agree with the full GPU runs of the same network on the same real tiles?"""
from common import *
R = Path("/home/alex/noir_ml/results/cmd_fullframe"); t = [0, 11, 33, 96, 103, 143, 170, 221]
g = np.stack([np.load(R/f"cmd_xb_cross_ast2{s}/f555w/val_recon.npy").reshape(-1, 128, 128)[t] for s in ("", "_s10", "_s11", "_s12")]).astype(float)
me = [np.load(f).reshape(-1, 128, 128) for f in sorted((H/"cache").glob("ours_real_*.npy"))]
box = lambda a: 9*uniform_filter(a, (0, 3, 3)); mad = lambda a: 1.4826*np.median(abs(a-np.median(a))); B = ((20, 21), (21, 22), (22, 23), (23, 23.8)); res = {b: ([], []) for b in B}
for i in range(4):          # stars chosen on three GPU runs; the fourth and the laptop run are both newcomers
    A = box((g.sum(0)-g[i])/3); k = (A >= maximum_filter(A, (0, 5, 5))) & (A > 5*SIG1); k[:, :4] = k[:, -4:] = 0; k[:, :, :4] = k[:, :, -4:] = 0; m = ZP-2.5*np.log10(A[k])
    for b in B:
        q = (m >= b[0]) & (m < b[1]); d = lambda x: -2.5*np.log10(np.maximum(box(x)[k][q], 1)/A[k][q])
        res[b][0].append(d(g[i])); res[b][1].extend([d(x) for x in me])
for b, r in res.items(): print(f"F555W {b[0]}-{b[1]} n {len(r[0][0]):4d} | "+" | ".join(f"{n}: shift {np.mean([np.median(x) for x in v]):+.3f} scatter {np.mean([mad(x) for x in v]):.3f}" for n, v in zip(("left-out GPU run", "laptop short run"), r)))
