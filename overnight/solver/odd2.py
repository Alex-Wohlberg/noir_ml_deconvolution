from score_lib import *; from report import load
np.set_printoptions(linewidth=200, suppress=True, precision=0); t = [37, 49, 63, 67]; y, x = 35, 63; w = np.s_[y-5:y+6, x-5:x+6]
r = refs('_ast1', 'f555w', t); a = load('s25_4', '_ast1')[0]; c = refs('_ast1', 'f555w', t, 'cmd_xb_cross')
for n, i in (('GPU run 0', r[0, 2]), ('GPU run 1', r[1, 2]), ('s25 seed1', a[0, 2]), ('CPU full', load('full450_part@160', '_ast1')[0][0, 2]), ('cross', c.mean(0)[2])): print(n); print(i[w])
q = planted('_ast1', 'f555w', [63]); print(q[np.hypot(q[:, 1]-y, q[:, 2]-x) < 8])
