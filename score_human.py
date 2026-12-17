"""Score pipeline output against your hand codes.

    py score_human.py pipeline_mine.jsonl human_train.jsonl [--exclude irr_sample.txt] [--only ids.txt] [--veto]

--exclude: leave out videos whose disagreements shaped the v2 prompt rules (the IRR sample),
           so the reported score is not inflated by them.

Reports, for all videos and per sample group (random/feed lists vs web/creator lists):
  political: precision, recall, F1 (political = 1; adjacent counted separately)
  stance (on videos both you and the pipeline call political): per-class F1 + recall
  lean (left / right / neutral-unclear): recall with 95% Wilson intervals
  adjacent: how many of your adjacent codes the pipeline also called adjacent
"""
import collections
import json
import math
import sys

LEAN = {"Pro Democrat": "left", "Anti Republican": "left", "Pro Republican": "right", "Anti Democrat": "right"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)


def f1(pairs):
    out = {}
    for c in sorted({t for t, _ in pairs}):
        tp = sum(t == c and p == c for t, p in pairs)
        fp = sum(t != c and p == c for t, p in pairs)
        fn = sum(t == c and p != c for t, p in pairs)
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        out[c] = (2 * pr * rc / (pr + rc) if pr + rc else 0, pr, rc, tp + fn)
    return out


def load(path):
    return {r["video_id"]: r for r in map(json.loads, open(path, encoding="utf-8")) if r.get("video_id")}


def block(name, ids, pred, gold):
    ids = [v for v in ids if v in pred]
    if not ids:
        return
    print(f"\n== {name}: {len(ids)} videos")
    pol = [("1" if gold[v]["political"] == "1" else "0", "1" if pred[v]["political"] == "1" else "0") for v in ids]
    p = f1(pol)
    if "1" in p:
        f, pr, rc, n = p["1"]
        print(f"political  F1 {f:.3f}  precision {pr:.3f}  recall {rc:.3f}  (n political = {n})")
    both = [v for v in ids if gold[v]["political"] == "1" and pred[v]["political"] == "1"]
    st = [(gold[v]["stance"], pred[v].get("llm_stance") or pred[v]["stance"]) for v in both]
    if st:
        sf = f1(st)
        macro = sum(x[0] for x in sf.values()) / len(sf)
        print(f"stance macro F1 {macro:.3f}  (on {len(st)} videos both call political)")
        for c, (f, pr, rc, n) in sf.items():
            print(f"   {c:16} F1 {f:.3f}  recall {rc:.3f}  n={n}")
        for side in ("left", "right"):
            g = [(t, q) for t, q in st if LEAN.get(t) == side]
            k = sum(LEAN.get(q) == side for _, q in g)
            r, lo, hi = wilson(k, len(g))
            print(f"   {side:5} recall {r:.3f}  95% CI [{lo:.2f}, {hi:.2f}]  n={len(g)}")
    adj = [v for v in ids if gold[v]["political"] == "adjacent"]
    if adj:
        k = sum(pred[v]["political"] == "adjacent" for v in adj)
        print(f"adjacent: pipeline agreed on {k}/{len(adj)}; called political {sum(pred[v]['political'] == '1' for v in adj)}")


def main(pred_path, gold_path, exclude=None, only=None, veto=False):
    import re
    pred, gold = load(pred_path), load(gold_path)
    if veto:   # stance step said "not political" -> count the video as not political
        n = 0
        for r in pred.values():
            if str(r.get("side", "")).strip().lower() == "not political" and r["political"] == "1":
                r["political"], n = "0", n + 1
        print(f"--veto: {n} videos moved to not political because the stance step said 'not political'")
    drop = set(re.findall(r"(\d{15,})", open(exclude, encoding="utf-8").read())) if exclude else set()
    keep = set(re.findall(r"(\d{15,})", open(only, encoding="utf-8").read())) if only else None
    if keep is not None:
        print(f"--only: scoring the {len(keep)} ids in {only}")
    ids = [v for v in gold if v in pred and v not in drop and (keep is None or v in keep)]
    if drop:
        print(f"excluding {len(drop)} ids from {exclude}")
    print(f"{len(ids)} videos in both files ({len(gold)} coded, {len(pred)} predicted)")
    block("ALL", ids, pred, gold)
    groups = collections.defaultdict(list)
    for v in ids:
        groups[gold[v].get("sample") or "unknown"].append(v)
    for g, vs in sorted(groups.items(), key=lambda x: -len(x[1])):
        block(f"sample = {g}", vs, pred, gold)


if __name__ == "__main__":
    args = sys.argv[1:]
    opt = {}
    for flag in ("--exclude", "--only"):
        if flag in args:
            i = args.index(flag); opt[flag[2:]] = args[i + 1]; args = args[:i] + args[i + 2:]
    veto = "--veto" in args
    args = [x for x in args if x != "--veto"]
    if len(args) != 2:
        raise SystemExit(__doc__)
    main(*args, veto=veto, **opt)
