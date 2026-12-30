"""Are the sharp peaks that recipe B adds real close pairs or pieces of bright stars? Frames 0-2 only."""
from improved_catalogue import *
import json
for s in (0, 1, 2):
    c, na = two("avg4", s, 6.); P_, Q = c["p"][:-na], c["p"][-na:]; fa = c["fv"][-na:]; d, j = cKDTree(P_).query(Q); r = fa/c["fv"][:-na][j]; own = []
    n = noise(); nt = stitch(np.repeat(np.repeat((n[V]/n[B])[:, None, None], 128, 1), 128, 2))
    for k in range(4): dk = G(image(f"r{k}", s, V), .4)+.5*nt*G(image(f"r{k}", s, B), .4); yy, xx = np.nonzero(tmax(dk)); own.append(cKDTree(np.c_[subpix(dk, yy, xx)]).query(Q)[0] <= 1)
    ds = G(image("solo", s, V), .4); yy, xx = np.nonzero(tmax(ds)); g = image("solo", s, V)[yy, xx]/n[V][tile_of(yy, xx)] > 2; sol = cKDTree(np.c_[subpix(ds, yy, xx)][g]); ang = [sol.query(P_[j]+(Q-P_[j])@np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]))[0] <= .8 for a in (1.57, 3.14, 4.71)]
    print(f"frame {s}: added {na}; distance to partner {np.percentile(d, [10, 50, 90]).round(2)}; brightness / partner {np.percentile(r, [10, 50, 90]).round(2)}; own peak in runs (0..4) {np.bincount(np.sum(own, 0), minlength=5)}; solo network peak there {(sol.query(Q)[0] <= .8).mean():.2f}, at the same distance in other directions {np.mean(ang):.2f}")
