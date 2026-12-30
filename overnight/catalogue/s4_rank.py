"""Hand-made rankings on the avg4 / rival candidate tables. Frames 1, 2."""
from feats import *
T = truth(DEV); S0 = (0,)+DEV
def run(m, rules):
    tab = {s: table(m, s) for s in S0}; ref = {"cats": {s: cat(tab[s]) for s in S0}}; print(f"\n{m}: gain over {m} with smoothed two-filter detection and sub-pixel centres")
    for nm, f in rules.items(): line(nm, {s: cat(tab[s], *f(tab[s])) for s in S0}, ref, T)
c = np.clip; VV, BB = "s"+V, "s"+B
both = {f"sv+{k}*sb": (lambda k: lambda o: (o[VV]+k*c(o[BB], -3, None), o[BB]))(k) for k in (.2, .4, .7)}
both.update({f"local noise {k}": (lambda k: lambda o: (o[VV]/np.sqrt(1+k*c(o["bg"+V]-20, 0, None)/20), o[BB]/np.sqrt(1+k*c(o["bg"+B]-10, 0, None)/10)))(k) for k in (.1, .3)})
both.update({f"crowd {k}": (lambda k: lambda o: (o[VV]/(1+k*o["crowd"]), o[BB]/(1+k*o["crowd"])))(k) for k in (.03, .1, .3)})
both.update({f"resid {k}": (lambda k: lambda o: (o[VV]+k*o["d"+V], o[BB]+k*o["d"+B]))(k) for k in (-.3, .15, .3)})
both.update({f"peaked: +{k}*(w0.8-w1.7)": (lambda k: lambda o: (o[VV]+k*(o["w0.8"+V]-o["w1.7"+V]), o[BB]+k*(o["w0.8"+B]-o["w1.7"+B])))(k) for k in (-.4, -.2, .2, .4)})
ours = {f"mean-{k}*scatter": (lambda k: lambda o: (o[VV]-k*o["rs"+V], o[BB]-k*o["rs"+B]))(k) for k in (.3, .6, 1., 1.5)}
ours.update({f"mean/sqrt(1+{k}*scatter^2)": (lambda k: lambda o: (o[VV]/np.sqrt(1+k*o["rs"+V]**2), o[BB]/np.sqrt(1+k*o["rs"+B]**2)))(k) for k in (.05, .15, .5)})
ours.update({f"runs {k}": (lambda k: lambda o: (o[VV]*(1-k*(4-o["nrun"])), o[BB]*(1-k*(4-o["nrun"]))))(k) for k in (.05, .15, .3)})
ours.update({f"wander {k}": (lambda k: lambda o: (o[VV]-k*o["wander"], o[BB]-k*o["wander"]))(k) for k in (1, 3)})
ours["minimum of runs"] = lambda o: (o["rm"+V], o["rm"+B]); ours["median of runs"] = lambda o: (np.median(o["r"+V], 1), np.median(o["r"+B], 1))
if __name__ == "__main__": run("avg4", {**both, **ours}); run("rival", both)
