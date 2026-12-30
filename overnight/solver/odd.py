from score_lib import *; from report import load
tiles = [37, 49, 63, 67]; s = Scorer([('_ast1', tiles)], 'f555w'); L = s.L[0]
fs = s.flux([load('s25_4', '_ast1')[0]]); fp = s.flux([load('full450_part@160', '_ast1')[0]])[0]; fc = s.flux([refs('_ast1', 'f555w', tiles, 'cmd_xb_cross')])
d = (fs.mean(0)-s.avg)*(1/np.median(s.avg[(s.m > 22) & (s.m < 22.5)])); i = np.argsort(-abs(d)*(s.m > 20))[:12]
print('  F555W  tile y x | light / 4-run average: s25_4 seeds | GPU singles | CPU full run at 160 | cross avg')
for k in i: print(f"{s.m[k]:.2f} {tiles[L['k'][k]]} {L['y'][k]} {L['x'][k]} |", *[f'{v[k]/s.avg[k]:.2f}' for v in fs], '|', *[f'{v[k]/s.avg[k]:.2f}' for v in s.F], '|', f'{fp[k]/s.avg[k]:.2f}', '|', f'{fc.mean(0)[k]/s.avg[k]:.2f}')
