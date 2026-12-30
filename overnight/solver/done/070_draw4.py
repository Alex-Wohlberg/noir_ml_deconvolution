g = [('_ast1', [37, 49, 63, 67])]
job('s25_4_draw4mid', g, 'f555w', schedule(25, rho_end=100, steps=4), [1, 2], draws=lambda t: 4 if 20 <= t <= 114 else 1)
