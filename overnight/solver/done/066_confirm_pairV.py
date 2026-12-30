# paired noise (+n, -n on successive iterations), chosen on ast1, confirmed on the ast2 tiles; same seeds as cV_s25_4
g = [('_ast2', [0, 11, 33, 96, 103, 143, 170, 221])]
job('cV_pair', g, 'f555w', schedule(25, rho_end=100, steps=4), [11, 12, 13, 14], noise='pair')
