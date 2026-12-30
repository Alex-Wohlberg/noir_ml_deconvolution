g = [('_ast1', [119, 131, 168, 202])]
sc = schedule(60, rho_end=100, steps=2); print(cum(sc)[-1])
job('s60_2', g, 'f555w', sc, [1, 2], snaps=(30, 40, 50, 55))
sc = schedule(60, rho_end=100, steps=1)
job('s60_1', g, 'f555w', sc, [1, 2], snaps=(30, 40, 50, 55))
