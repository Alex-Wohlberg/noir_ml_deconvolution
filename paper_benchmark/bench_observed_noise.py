"""Runs the project's own photometry_benchmark.py unchanged, except for the detection cut. The truth image of a point-source simulation has zero background scatter, so the
script's 'N sigma' cut would be zero and it would ask for stars of 28th magnitude. Here a source must hold N x 881 of light in its 3x3 box (881 = an isolated star at S/N = 1 in the
OBSERVED image), the same for truth and every method. The cut is on the box, not the brightest pixel, because a peak-pixel cut favours whichever image puts all light in one pixel."""
import sys; sys.path.insert(0, "/home/alex/noir_ml/mycode"); import benchmark_eval as B, photometry_benchmark as Q
N = float(sys.argv[sys.argv.index("--nsigma")+1]); keep = lambda r: (r[0][r[1] >= N*881.], r[1][r[1] >= N*881.]) if len(r[1]) else r
one, two = B.detect_and_measure, Q.detect_at
Q.detect_and_measure = lambda *a, **k: keep(one(*a, **k)); Q.detect_at = lambda *a, **k: keep(two(*a, **k)); Q.main()
