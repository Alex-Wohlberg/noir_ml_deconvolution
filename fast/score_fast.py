"""score_fast.py [rehearse]   145 against 450 iterations on planted frames 1-4 (rules: fast/RULES.md), with the frozen functions of overnight/retrain/score_retrain.py.
rehearse: seeds 10 and 11 against 12 and first, all 450 iterations: shows how much two equally good pairs differ, and tests this script."""
import sys; from pathlib import Path; H = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(H/"overnight/retrain")]; sys.dont_write_bytecode = True
import numpy as np, score_retrain as S
reh = "rehearse" in sys.argv; fr = (1, 2, 3, 4); arm = dict(long=("cmd_xb_cross", ("_s10", "_s11")), short=("cmd_xb_cross", ("", "_s12")) if reh else ("cmd_x145_cross", ("_s10", "_s11")))
T = {s: dict(np.load(S.D/f"m32_ast/ast{s}_stars.npz")) for s in fr}; cat = {(a, s): S.catalogue(arm[a], s) for a in arm for s in (0, *fr)}; zp = {"long": S.zeros(cat, "long", fr, T)}; zp["short"] = zp["long"]      # one zero point, so a shift shows
al = lambda k: np.concatenate([T[s][k] for s in fr]); v, x, y = al("v"), al("x"), al("y"); cell = (y//256).astype(int)*8+(x//256).astype(int); F = (v >= 22.5) & (v < 24); mad = lambda q: 1.4826*np.nanmedian(abs(q-np.nanmedian(q))); ok = []; bad = False
for n, (how, k) in S.LISTS.items():
    o = {a: S.score(cat, a, fr, T, zp[a], how, k) for a in arm}; d, e = S.jack(lambda m: S.comp(o["short"], m & F)-S.comp(o["long"], m & F), cell); ok.append(d > -1); bad |= d < -1 and d+2*e < -1; print(f"{n:24s} short - long {d:+.2f} +- {e:.2f} points   {'ok' if ok[-1] else 'NO'}")
    if n in ("F555W, 5 sigma", "both filters, 5 sigma"):
        w, q = ("brightness", 2) if how == "v" else ("colour", 3); both = np.isfinite(o["short"][q]) & np.isfinite(o["long"][q])
        for lo, hi in ((21, 22.5), (22.5, 24)): m = both & (v >= lo) & (v < hi); r, e = S.jack(lambda c: mad(o["short"][q][m & c])/mad(o["long"][q][m & c]), cell); ok.append(r <= 1.05); print(f"   {w} scatter {lo}-{hi}: {r:.3f} +- {e:.3f} times   {'ok' if ok[-1] else 'NO'}")
        m = both & (v >= 23) & (v < 24); r, e = S.jack(lambda c: np.median((o["short"][q]-o["long"][q])[m & c]), cell); ok.append(abs(r) < .02); print(f"   median {w} shift 23-24: {r:+.4f} +- {e:.4f} mag   {'ok' if ok[-1] else 'NO'}")
o = {a: S.score(cat, a, fr, T, zp[a], *S.LISTS["both filters, 5 sigma"]) for a in arm}; dv, dc = (o["short"][q]-o["long"][q] for q in (2, 3)); print("median brightness shift per half magnitude, stars found by both, both filters:")
for nm, d in (("F555W", dv), ("F435W", dv+dc)):
    r = [S.jack(lambda c: np.nanmedian(d[c & np.isfinite(d) & (v >= lo) & (v < lo+.5)]), cell) for lo in np.arange(21, 24, .5)]; good = all(abs(x) < .02 for x, _ in r); ok.append(good); print(f"   {nm} 21..24: "+"  ".join(f"{x:+.4f}+-{e:.4f}" for x, e in r)+f"   {'ok' if good else 'NO'}")
print("VERDICT", "ADOPT" if all(ok) else "REJECT" if bad else "UNDECIDED", "(rehearsal: both sides are 450 iterations)" if reh else "")
