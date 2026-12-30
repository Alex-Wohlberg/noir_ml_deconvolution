"""prints pilot.txt from the pilot checkpoints: every variant on the same validation batches, paired"""
from g2 import *
L = {f.stem: torch.load(f, weights_only=False) for f in sorted(NETS.glob("G2_*_2.pt"))}; g = L["G2_one_2"]["val"][:, 0]; one = L["G2_one_2"]["val"][:, -1]; se = lambda d: f"{1e4*d.mean():+.1f} +- {1e4*d.std()/len(d)**.5:.1f}"
print("Pilot, 30 December 2026. Base G, 500 steps with a full cosine, seed 2, one training each. Validation: 24 batches of 4 simulated scenes, 60 new image sets (seeds 31230, 31231), never used elsewhere.")
print(f"Validation loss of G itself: {g.mean():.5f}. For scale: P, which is about 1 point of completeness worse than G, is +48 (all in units of 1e-4).\n\nvariant      settings                                                              loss - G        loss - G2_one   trained weights")
for k, c in L.items(): v = c["val"][:, -1]; m = c["m"]; print(f"{k[:-2]:12s} {str(c['cfg']):88s} {se(v-g):14s}  {se(v-one):14s}  {sum(t.numel() for n, t in m.items() if n[:2] == 'd.' or c['cfg']['along'])}")
