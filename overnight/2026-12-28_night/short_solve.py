"""short_solve.py BAND SEED    present network (cross), clean real frame, 8 tiles that each hold a bright star the full runs dim. One full solve (450 iterations, 1172 calls);
images kept at iterations 80, 100, 145, 450, plus 's89': the state at 80 finished in 9 quick steps (rho to 100). Rule: PLAN.md task 2."""
import sys; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent/"solver"), str(H.parents[1])]; sys.dont_write_bytecode = True
import numpy as np, torch, time, os, solve_lib as L; from starfield import encode, NORM; from red_pnp_deconvolve import TorchNorm; os.chdir(H.parents[1]); torch.set_num_threads(int(os.environ.get("NT", 3)))
band, seed = sys.argv[1], int(sys.argv[2]); TILES = [45, 61, 79, 113, 190, 219, 225, 239]; k = ("f435w", "f555w").index(band); out = H/f"short/{band}_{seed}.npz"; out.parent.mkdir(exist_ok=True)
if out.exists(): sys.exit()
net, ck = L.network("/home/alex/noir_ml/savestates/2026-12-26_cross_avg4/checkpoints_from_vista/ckpt_m32xb_cross/best.pt"); assert ck["cross_band"] == "cross"
q = {b: L.data(ck, "", b, TILES) for b in ("f435w", "f555w")}; z = {b: encode(q[b][0], NORM[i]["observed"]) for i, b in enumerate(("f435w", "f555w"))}; other = "f435w" if k else "f555w"
d = (q[band][0], torch.cat([z[band], z[other], torch.full_like(z[band], k)], 1), q[band][2], TorchNorm(NORM[k]["ideal"])); full = L.schedule(450); print(band, seed, "calls planned", sum(len(g) for *_, g in full), {n: sum(len(g) for *_, g in full[:n]) for n in (80, 100, 145)}, flush=True); t = time.time(); gens = [torch.Generator().manual_seed(1000*seed+i) for i in range(8)]
if "check" in sys.argv: r, S, c = L.solve(net, d, band, full[:5], [0]*8, verbose=1); print("s per call", (time.time()-t)/c); sys.exit()
r, S, c = L.solve(net, d, band, full, None, gens=gens, snaps=(80, 100, 145), state=True, ckpt=str(out)+".ck"); g2 = [torch.Generator().manual_seed(77000+1000*seed+i) for i in range(8)]; r80 = full[79][0]; fin = L.knots(f"0:{r80*(100/r80)**(1/9)},8:100"); s89, _, c2 = L.solve(net, d, band, fin, None, gens=g2, z0=S[80][0], u0=S[80][1])
np.savez(out, tiles=TILES, full=r, s89=s89, calls89=S[80][2]+c2, **{f"it{n}": S[n][0][:, 0].numpy() for n in S}, **{f"calls{n}": S[n][2] for n in S}, callsfull=c); print("done", band, seed, c, "calls", round(time.time()-t), "s", flush=True)
