from score_lib import *
# tiles: random among those with >= 3 stars brighter than F555W 19.5 (cross avg4 list), so bright-star drift can be measured too
n = np.zeros(256, int)
for i in range(0, 256, 32):
    L = starlist('_ast1', 'f555w', list(range(i, i+32))); k = L['k'][L['m'] < 19.5]+i; np.add.at(n, k, 1)
print(np.bincount(n)); ok = np.flatnonzero(n >= 3); r = np.random.default_rng(11).permutation(ok); print('order', r[:16], n[r[:16]])
