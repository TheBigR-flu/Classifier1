"""Score the v4 candidates side by side on the TUNE half (drafted by Claude, Dec 5 2026).

    py compare_models.py human_train.jsonl gold_tune.txt v3c=results\\pipeline_v3c_tune.jsonl TA=... TAC=... CX=...

Adds a 5th candidate, COMMITTEE: majority vote of the others' left/right/neutral calls (ties -> Unclear).
Ranks by the WORSE of left and right recall (equity first), then political F1.
"Thin" = under 60 characters of real content (description without hashtags + on-screen text + speech).
"""
import json, random, re, sys
from collections import Counter

LEAN = {"Pro Democrat": "L", "Anti Republican": "L", "Pro Republican": "R", "Anti Democrat": "R"}
STANCES = ["Pro Democrat", "Anti Democrat", "Pro Republican", "Anti Republican", "Neutral", "Unclear"]


def load(p):
    return {json.loads(l)["video_id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def content(t):
    keep = []
    for line in t.split("\n"):
        m = re.match(r"\s*([A-Za-z -]+):\s*(.*)", line)
        if m and m.group(1) in ("Description", "On-screen text", "Spoken"):
            keep.append(re.sub(r"#\S+", "", m.group(2)))
    return " ".join(keep).strip()


def vetoed(r):
    for k in ("side", "takes_side", "verdict"):
        if str(r.get(k, "")).strip().lower().startswith("not"):
            return True
    return False


def pred(r):
    """(political '1'/'0', stance) with the veto applied."""
    if r is None or r["political"] != "1" or vetoed(r):
        return "0", "none"
    return "1", (r.get("llm_stance") or r["stance"] or "Unclear")


def lean(pol, st):
    return "X" if pol != "1" else LEAN.get(st, "N")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0, 0
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5) / d
    return p, c - h, c + h


def committee(models, vid):
    votes = []
    for m in models.values():
        votes.append(lean(*pred(m.get(vid))))
    c = Counter(v for v in votes if v != "X")
    if votes.count("X") > len(votes) / 2:
        return "0", "none"
    if not c:
        return "0", "none"
    top = c.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return "1", "Unclear"
    win = top[0][0]
    for name in ("CASCADE", "RESCUE", "RETRIEVE", "SCALE", "BIG", "TAC", "TA", "CX", "v3c", "v2"):   # label from first agreeing member
        if name in models:
            pol, st = pred(models[name].get(vid))
            if lean(pol, st) == win:
                return pol, st
    return "1", "Neutral" if win == "N" else "Unclear"


def acc_err(pairs, reps=200):
    rng, E = random.Random(7), {"L": [[], []], "R": [[], []]}
    for _ in range(reps):
        rng.shuffle(pairs)
        fit, test = pairs[: len(pairs) // 2], pairs[len(pairs) // 2:]
        for c in E:
            pos = [p for t, p in fit if t == c]; neg = [p for t, p in fit if t != c]
            tpr = sum(p == c for p in pos) / max(1, len(pos)); fpr = sum(p == c for p in neg) / max(1, len(neg))
            q = sum(p == c for _, p in test) / len(test); true = sum(t == c for t, _ in test) / len(test)
            a = min(1, max(0, (q - fpr) / (tpr - fpr))) if tpr > fpr else q
            E[c][0].append(abs(q - true)); E[c][1].append(abs(a - true))
    return {c: (sum(E[c][0]) / reps, sum(E[c][1]) / reps) for c in E}


def main():
    gold = load(sys.argv[1])
    ids = [v for v in re.findall(r"\d{15,}", open(sys.argv[2], encoding="utf-8").read()) if v in gold]
    models = {}
    for arg in sys.argv[3:]:
        name, path = arg.split("=", 1)
        try:
            models[name] = load(path)
        except FileNotFoundError:
            print(f"(skipping {name}: {path} not found)")
    preds = {name: {v: pred(m.get(v)) for v in ids} for name, m in models.items()}
    if len(models) >= 3:
        preds["COMMITTEE"] = {v: committee(models, v) for v in ids}
    thin = {v: len(content(gold[v]["text"])) < 60 for v in ids}
    g = {v: (gold[v]["political"], gold[v]["stance"]) for v in ids}
    rows = []
    print(f"TUNE half: {len(ids)} videos, {sum(gold[v]['political'] == '1' for v in ids)} political, "
          f"{sum(lean(*g[v]) == 'L' for v in ids)} left, {sum(lean(*g[v]) == 'R' for v in ids)} right\n")
    for name, P in preds.items():
        tp = sum(P[v][0] == "1" and g[v][0] == "1" for v in ids)
        fp = sum(P[v][0] == "1" and g[v][0] != "1" for v in ids)
        fn = sum(P[v][0] != "1" and g[v][0] == "1" for v in ids)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        res = {}
        for s in "LR":
            pos = [v for v in ids if lean(*g[v]) == s]
            called = [v for v in ids if lean(*P[v]) == s]
            k = sum(lean(*P[v]) == s for v in pos)
            res[s] = (wilson(k, len(pos)), k / max(1, len(called)), len(pos),
                      sum(lean(*P[v]) == s for v in pos if thin[v]) / max(1, sum(thin[v] for v in pos)),
                      sum(lean(*P[v]) == s for v in pos if not thin[v]) / max(1, sum(not thin[v] for v in pos)))
        both = [v for v in ids if g[v][0] == "1" and P[v][0] == "1"]
        f1s = []
        for c in STANCES:
            t = sum(g[v][1] == c and P[v][1] == c for v in both)
            a = sum(P[v][1] == c for v in both); b = sum(g[v][1] == c for v in both)
            if b:
                f1s.append(2 * t / max(1, a + b))
        acc = acc_err([(lean(*g[v]), lean(*P[v])) for v in ids])
        rows.append((min(res["L"][0][0], res["R"][0][0]), f1, name, res, sum(f1s) / max(1, len(f1s)), acc))
    rows.sort(key=lambda r: (-r[0], -r[1]))
    print(f"{'model':10} {'pol F1':>7} {'stance F1':>9} | {'LEFT recall [95% CI]':>22} {'prec':>5} {'thin':>5} {'rich':>5}"
          f" | {'RIGHT recall [95% CI]':>22} {'prec':>5} {'thin':>5} {'rich':>5} | {'gap':>5} | ACC err L/R (raw->ACC)")
    for worst, f1, name, res, sf1, acc in rows:
        L, R = res["L"], res["R"]
        fmt = lambda x: f"{x[0][0]:.2f} [{x[0][1]:.2f},{x[0][2]:.2f}]"
        print(f"{name:10} {f1:7.3f} {sf1:9.3f} | {fmt(L):>22} {L[1]:5.2f} {L[3]:5.2f} {L[4]:5.2f}"
              f" | {fmt(R):>22} {R[1]:5.2f} {R[3]:5.2f} {R[4]:5.2f} | {abs(L[0][0] - R[0][0]):5.2f} |"
              f" {acc['L'][0]:.3f}->{acc['L'][1]:.3f} / {acc['R'][0]:.3f}->{acc['R'][1]:.3f}")
    print("\nRanked by the worse of left/right recall (equity first), then political F1.")
    print("'Sufficient' (set Dec 5, before these runs): rich-text left AND right recall >= 0.75, gap <= 0.10.")
    print("Tune-half numbers are for CHOOSING a model, not for reporting.")


if __name__ == "__main__":
    main()
