#!/usr/bin/env bash
# state of the folder, to compare before and after the move; writes nothing in the project
cd /home/alex/noir_ml/mycode; PY=/opt/conda/miniconda3/envs/py313/bin/python; export PYTHONPYCACHEPREFIX=/tmp/claude-1000/s/196184181618/scratchpad/pyc
echo "files $(find . -path ./.git -prune -o -path ./overnight -prune -o -name __pycache__ -prune -o -type f -print | wc -l)"; echo "bytes $(find . -path ./.git -prune -o -path ./overnight -prune -o -name __pycache__ -prune -o -type f -printf '%s\n' | awk '{s+=$1} END{print s}')"
$PY - <<'P'
import ast,glob,importlib.util,sys,os; sys.path.insert(0,"."); bad=[]; miss=set(); loc={f[:-3] for f in glob.glob("*.py")}
for f in sorted(glob.glob("*.py")):
    try: t=ast.parse(open(f).read())
    except SyntaxError: bad.append(f); continue
    for n in ast.walk(t):
        for m in ([a.name for a in n.names] if isinstance(n,ast.Import) else [n.module] if isinstance(n,ast.ImportFrom) and n.module and not n.level else []):
            r=m.split(".")[0]
            if r not in loc and importlib.util.find_spec(r) is None: miss.add((f,r))
print("do not parse",bad); print("imports not found",len(miss),sorted(miss))
P
for f in *.sh *.slurm; do bash -n "$f" || echo "bad $f"; done
(cd overnight/retrain && sha256sum --quiet -c FROZEN.sha256 && echo retrain ok); (cd overnight/hybrid && sha256sum --quiet -c FROZEN.sha256 && echo hybrid ok)
$PY -c "import ast_score, rl_rival, cmd_forced, benchmark_eval, starfield; print('imports work', ast_score.noise()['f555w'].mean())"
git status --porcelain | grep -v '^??' | sort | sha256sum
