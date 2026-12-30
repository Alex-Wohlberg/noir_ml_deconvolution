"""Do the planted stars carry the known light and the intended PSF? planted frame minus clean frame."""
from plant import *
yy, xx = np.mgrid[-10:11, -10:11]
for s, kind in KIND.items():
    t = np.load(OUT/f"ast{s}_stars.npz"); S = OUT
    for b, k in (("f435w", "fb"), ("f555w", "fv")):
        d = fits.getdata(OUT/f"ast{s}_{b}.fits").astype(float)-rd(FILES[b][0]); n = t["v"] < 21; I = np.flatnonzero(n & (t["x"] > 30) & (t["x"] < 2018) & (t["y"] > 30) & (t["y"] < 2018)); lt, cx, cy, tt = [], [], [], []
        for i in I: a, c = int(round(t["x"][i])), int(round(t["y"][i])); q = d[c-10:c+11, a-10:a+11]; m = np.hypot(xx, yy) <= 5; lt.append(q.sum()/t[k][i]); cx.append((q*m*xx).sum()/(q*m).sum()+a-t["x"][i]); cy.append((q*m*yy).sum()/(q*m).sum()+c-t["y"][i])
        p, q0, q1 = A.stamp(b); want = p[q0-10:q0+11, q1-10:q1+11].sum(); print(s, kind, b, len(I), "stars V<21: light in 21 px box / known light", np.median(lt).round(4), "(stamp holds", want.round(4), ") all light added / known", (d.sum()/t[k].sum()).round(4), "| centre offset x, y", np.median(cx).round(3), np.median(cy).round(3), flush=True)
