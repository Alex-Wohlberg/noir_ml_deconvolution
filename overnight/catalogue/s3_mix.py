"""Do other images we already have (solo run, previous model, the rival's method itself) add information to avg4?"""
from s2_detect import *
T = truth(DEV); ref = {"cats": {s: build("avg4", s, w=.7, comb=.5) for s in (0,)+DEV}}; print("gain over avg4 with w=0.7 comb=0.5 sub-pixel")
for mix in ((("avg4", .85), ("solo", .15)), (("avg4", .7), ("solo", .3)), (("avg4", .7), ("old4", .3)), (("avg4", .5), ("old4", .5)), (("avg4", .75), ("rival", .23)), (("avg4", .5), ("rival", .46)), (("avg4", .25), ("rival", .69)), (("avg4", .4), ("old4", .3), ("rival", .28)), "r0", "rival"):
    import s2_detect; s2_detect._mem.clear(); line("+".join(f"{a}*{w}" for a, w in mix) if isinstance(mix, tuple) else mix, {s: build(mix, s, w=.7, comb=.5) for s in (0,)+DEV}, ref, T)
