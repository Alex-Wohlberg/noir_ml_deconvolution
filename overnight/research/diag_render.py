"""Why does PSF * ideal not explain the simulated observed tile to the noise? Splits the leftover into its causes. Interior pixels."""
import torch, models as M, starfield as S
torch.set_num_threads(1); r = M.Render(); c = lambda q: q[..., 20:-20, 20:-20]
def left(faint, noise, near=None):
    keep = S.FAINT; S.FAINT = keep if faint else (0., 0.); sf = S.StarField(patch=128, seed=4); o, tr, _ = sf.scenes(3, plain=True, noise=noise); S.FAINT = keep; out = []
    for b in (0, 1):
        z = S.encode(o[:, b:b+1], S.NORM[b]["observed"]); cond = torch.cat([z, z*0, torch.full_like(z, b)], 1); q = c(torch.sinh(r(S.encode(tr[:, b:b+1], M.IDEAL), cond)[:, :1]))
        br = c(torch.nn.functional.max_pool2d((tr[:, b:b+1] > 30*S.SIGMA_DET[b]).float(), 9, 1, 4)).bool(); out += [q.std().item(), q[br].std().item(), q[~br].std().item(), br.float().mean().item()]
    return "  ".join(f"{v:5.2f}" for v in out)
print("columns, per band: all pixels | within 4 px of a star of S/N > 30 | elsewhere | share of pixels near such a star")
print("                                      F435W                       F555W")
print("full simulation                    ", left(True, True)); print("no unresolved starlight            ", left(False, True)); print("no unresolved starlight, no noise  ", left(False, False))
