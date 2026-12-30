"""CPU-fast, numerically equivalent forward pass of a normless ConditionalFlatCNN.

Every 3x3 (dilated) convolution is done by the Winograd F(4x4,3x3) identity, which
needs 2.25 multiplications per pixel instead of 9 (wino.c). Same weights, same
maths; differences are float32 rounding only (run this file to print them).
CPU experiments only; nothing in production uses it.
Build: gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC wino.c -o wino.so -lm
"""
import ctypes, sys; from pathlib import Path; sys.path.insert(0, '/home/alex/noir_ml/mycode')
import numpy as np, torch
G = np.array([[1/4,0,0],[-1/6,-1/6,-1/6],[-1/6,1/6,-1/6],[1/24,1/12,1/6],[1/24,-1/12,1/6],[0,0,1]], float)
LIB = ctypes.CDLL(str(Path(__file__).with_name('wino.so')))
P = lambda a: ctypes.c_void_p(a.ctypes.data)

def aligned(shape):
    n = int(np.prod(shape)); b = np.zeros(n+16, np.float32); o = (-b.ctypes.data % 64)//4; return b[o:o+n].reshape(shape)

class FastNet(torch.nn.Module):
    def __init__(s, model):
        super().__init__(); assert model.norm_kind == "none"
        s.m, s.dil = model, model.dilations; s.C = C = model.blocks[0].conv.weight.shape[0]; s.W = []; s.idx = {}
        for b in model.blocks:
            w = b.conv.weight.detach().double().numpy()                 # out,in,3,3
            W = np.einsum('ai,bj,ocij->abco', G, G, w).reshape(36, C, C//16*0+C)
            p = aligned((36, C//16, C, 16)); p[:] = W.reshape(36, C, C//16, 16).transpose(0, 2, 1, 3)
            s.W.append((p, b.conv.bias.detach().numpy().copy()))
    def parameters(s, recurse=True): return s.m.parameters()
    def index(s, B, H, W, d):
        if (B, H, W, d) in s.idx: return s.idx[B, H, W, d]
        gi, oi = [], []
        for r in range(d):
            for c in range(d):
                for a in range(-(-len(range(r, H, d))//4)):
                    for b in range(-(-len(range(c, W, d))//4)):
                        yy = r+d*(4*a-1+np.arange(6)); xx = c+d*(4*b-1+np.arange(6)); Y, X = np.meshgrid(yy, xx, indexing='ij')
                        q = np.where((Y >= 0) & (Y < H) & (X >= 0) & (X < W), Y*W+X, -1); gi.append(q.ravel()); oi.append(q[1:5, 1:5].ravel())
        f = lambda g: np.concatenate([np.where(np.array(g) >= 0, np.array(g)+i*H*W, -1) for i in range(B)]).astype(np.int32)
        s.idx[B, H, W, d] = r = (f(gi), f(oi)); return r
    @torch.inference_mode()
    def forward(s, x_t, y, t):
        B, _, H, W = x_t.shape; assert (t == t[0]).all(); m = s.m; C = s.C
        e = m.t_embed(t[:1]); z = m.head(torch.cat([x_t, y], 1)).permute(0, 2, 3, 1).reshape(-1, C).contiguous().numpy(); o = np.empty_like(z)
        for k, b in enumerate(m.blocks):
            g, bt = (a[0].contiguous().numpy() for a in b.film(e).chunk(2, -1)); g = 1+g
            gi, oi = s.index(B, H, W, s.dil[k]); w, bias = s.W[k]
            LIB.block(P(z), len(gi), P(gi), P(oi), P(w), P(bias), P(g), P(bt), P(o), C); z, o = o, z
        return m.tail(torch.from_numpy(z).view(B, H, W, C).permute(0, 3, 1, 2).contiguous())

if __name__ == '__main__':
    import time; from model_denoise import load_checkpoint
    torch.set_num_threads(3)
    for p in ['/home/alex/noir_ml/results/twoband/best.pt', '/home/alex/noir_ml/global/ml-decon/m32sim_arms/ckpt_m32sim_f555w_small/best.pt']:
        m, T, ck = load_checkpoint(p, 'cpu'); f = FastNet(m)
        for B in (1, 4):
            x, y = torch.rand(B, 1, 128, 128), torch.rand(B, 1, 128, 128); t = torch.full((B,), 5); f(x, y, t); s = time.time(); c = time.process_time()
            for _ in range(3): a = f(x, y, t)
            print(B, 's per tile-call', (time.time()-s)/3/B, 'cpu-s', (time.process_time()-c)/3/B, flush=True)
            if B == 1:
                with torch.inference_mode(): r = m(x, y, t)
                print('max|diff|', float((a-r).abs().max()), 'rms diff', float((a-r).pow(2).mean().sqrt()), 'rms output', float(r.pow(2).mean().sqrt()))
