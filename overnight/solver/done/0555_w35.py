# slow only where star positions are decided (t 114 -> 20), fast before and after
import solve_lib, importlib; importlib.reload(solve_lib); from solve_lib import knots
g = [('_ast2', [0, 11, 33, 96, 103, 143, 170, 221])]; sc = knots('0:0.1,3:0.277,38:5.2,46:100'); print([t for _, t, _ in sc], cum(sc)[-1])
job('cV_w35', g, 'f555w', sc, [11, 12, 13], snaps=(40,))
