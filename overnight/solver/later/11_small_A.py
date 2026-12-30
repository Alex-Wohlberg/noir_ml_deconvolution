g = [('_ast1', [37, 49, 63, 67])]; sn, sck = network(SMALL); kw = dict(fn=sn, ckd=sck)
for n, it, st in (('sm_n60_4', 60, 4), ('sm_n60_2', 60, 2), ('sm_n60_1', 60, 1), ('sm_n25_4', 25, 4), ('sm_n140_1', 140, 1), ('sm_n25_2', 25, 2)):
    job(n, g, 'f555w', schedule(it, rho_end=100, steps=st), [1, 2, 3], **kw)
