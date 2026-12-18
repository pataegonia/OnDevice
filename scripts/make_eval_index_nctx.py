"""Write an N-context-view copy of assets/evaluation_index_re10k.json (2026-12-17).

Each scene keeps its targets and its two original context frames, which stay the first and the
last of the N. The other N - 2 are spaced evenly over the frames in between that are not
targets, so the N-view context contains the 2-view one, and a target is a context view only
where it already is in the 2-view index (a target on an original context frame).

    python scripts/make_eval_index_nctx.py 8   # -> assets/evaluation_index_re10k_nctx8.json
"""
import json
import sys
from pathlib import Path

n = int(sys.argv[1])
src = Path("assets/evaluation_index_re10k.json")
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"assets/evaluation_index_re10k_nctx{n}.json")
index = json.loads(src.read_text())
out, dropped, endpoint_targets = {}, 0, 0
for scene, entry in index.items():
    if entry is None:
        out[scene] = None
        continue
    c0, c1 = entry["context"]
    targets = set(entry["target"])
    endpoint_targets += bool(targets & {c0, c1})
    cand = [c0] + [f for f in range(c0 + 1, c1) if f not in targets] + [c1]
    if len(cand) < n:
        out[scene] = None
        dropped += 1
        continue
    ctx = [cand[round((len(cand) - 1) * i / (n - 1))] for i in range(n)]
    assert len(set(ctx)) == n and ctx[0] == c0 and ctx[-1] == c1, (scene, ctx)
    assert not set(ctx[1:-1]) & targets, (scene, ctx)
    out[scene] = {"context": ctx, "target": entry["target"]}
dst.write_text(json.dumps(out))
kept = sum(v is not None for v in out.values())
print(f"{dst}: {kept} scenes with {n} context views, {dropped} dropped (too few frames), "
      f"{endpoint_targets} scenes with a target on an original context frame")
