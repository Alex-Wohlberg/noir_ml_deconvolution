# B: the production schedule, 4 steps, to iteration 200, with snapshots = "stop early at k"
g = [('_ast1', [119, 131, 168, 202])]
job('full200', g, 'f555w', schedule(200), [1], snaps=(20, 40, 60, 80, 90, 100, 110, 120, 130, 140, 150, 160, 180, 200))
