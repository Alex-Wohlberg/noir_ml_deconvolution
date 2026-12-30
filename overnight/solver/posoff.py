from score_lib import *; from report import load
for g, names in (([('_ast2', [0,11,33,96,103,143,170,221])], ['cV_s25_4', 'cV_s25_4~4']), ([('_ast1', [37,49,63,67])], ['s25_4', 'full450', 'full450@60'])):
    s = Scorer(g, 'f555w'); q = (s.m > 19) & (s.m < 22); P = s.pos(s.ref); A = P.mean(0)
    f = lambda p: ' '.join(f'{np.mean(np.clip(p[c][q]-A[c][q], -.5, .5)):+.4f}+-{np.std(np.clip(p[c][q]-A[c][q], -.5, .5))/q.sum()**.5:.4f} rms {np.std(np.clip(p[c][q]-A[c][q], -.5, .5)):.3f}' for c in (0, 1))
    print(g, 'n', q.sum(), ' y offset, x offset from the mean of the GPU runs')
    for i in range(4): print('  GPU run', i, f(P[i]))
    for n in names:
        p = s.pos([load(n, x)[0] for x, _ in g]); [print('  ', n, i, f(a)) for i, a in enumerate(p[:3])]
