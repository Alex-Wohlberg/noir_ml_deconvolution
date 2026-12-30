# the production pace (5% per iteration) down to t = 20, then a fast finish: is the extra pixel-hopping of the short schedules the pace, or CPU against GPU?
g = [('_ast2', [0, 11, 33, 96, 103, 143, 170, 221])]; sc = knots('0:0.1,80:4.956,88:100'); print([t for _, t, _ in sc][::8], cum(sc)[-1])
job('cV_s80', g, 'f555w', sc, [11, 12], snaps=(40, 60))
