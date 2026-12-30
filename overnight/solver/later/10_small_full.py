g = [('_ast1', [37, 49, 63, 67])]
sn, sck = network(SMALL)
job('sm_full450', g, 'f555w', schedule(450), [1, 2, 3, 4], fn=sn, ckd=sck, snaps=tuple(range(20, 100, 20))+tuple(range(100, 450, 5)), batch=8)
