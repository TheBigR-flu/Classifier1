"""CASCADE (v4.1): target-attitude first, then creator history, then a fallback model (drafted by Claude, Dec 5 2026).

    py cascade.py --primary results\\pipeline_v4tac_tune.jsonl --prompt-name p6_v4tac --fallback results\\pipeline_mine.jsonl
                  --creator-table creator_table.json --out results\\pipeline_v5cascade_tune.jsonl

1. Re-read the primary (TA/TAC) answer from llm_cache.jsonl with the v4.1 parser (bigger party/issue table;
   clear target attitudes beat "takes no side").
2. If it takes a side -> done. If it says "not political" -> not political.
3. If it abstains (Neutral/Unclear): use the creator history (hand codes of the creator's OTHER videos).
4. No history: use the fallback model's label (v2, the most even-handed earlier version).
"""
import argparse, json, re
from collections import Counter
import v4_parsers as V

LEAN = {"Pro Democrat": "L", "Anti Republican": "L", "Pro Republican": "R", "Anti Democrat": "R"}


def read(p):
    return {json.loads(l)["video_id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def history(vid, text, ctab):
    m = re.search(r"Creator: @(\S+)", text or "")
    if not m or not ctab:
        return None
    o = [x for k, x in ctab.get(m.group(1).lower(), {}).items() if k != vid]
    l, r = o.count("left"), o.count("right")
    return "L" if l > r else ("R" if r > l else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True); ap.add_argument("--prompt-name", required=True, nargs="+")
    ap.add_argument("--fallback"); ap.add_argument("--creator-table"); ap.add_argument("--out", required=True)
    ap.add_argument("--texts", default="human_train.jsonl"); ap.add_argument("--cache", default="llm_cache.jsonl")
    a = ap.parse_args(argv)
    prim, fb = read(a.primary), (read(a.fallback) if a.fallback else {})
    ctab = json.load(open(a.creator_table, encoding="utf-8")) if a.creator_table else None
    text = {r["video_id"]: r.get("text", "") for r in read(a.texts).values()}
    raw = {}
    for l in open(a.cache, encoding="utf-8"):
        r = json.loads(l)
        if r.get("prompt") in a.prompt_name:
            raw[r["video_id"]] = r.get("raw", "")
    src = Counter()
    with open(a.out, "w", encoding="utf-8") as fh:
        for vid, r in prim.items():
            r = dict(r)
            if r["political"] == "1":
                st = V.parse_targets(raw[vid])[0] if vid in raw else (r.get("llm_stance") or "Unclear")
                if st == "not political":
                    r.update(political="0", llm_stance="", stance="none", source="primary: not political")
                elif st in LEAN:
                    r.update(llm_stance=st, stance=st, source="primary")
                else:
                    h = history(vid, text.get(vid), ctab)
                    f = fb.get(vid, {})
                    fst = f.get("llm_stance") or f.get("stance") if f.get("political") == "1" else None
                    if h:
                        lab = fst if LEAN.get(fst) == h else ("Anti Republican" if h == "L" else "Anti Democrat")
                        r.update(llm_stance=lab, stance=lab, source="creator history")
                    elif fst in LEAN:
                        r.update(llm_stance=fst, stance=fst, source="fallback")
                    else:
                        r.update(llm_stance=st or "Unclear", stance=st or "Unclear", source="abstain")
                r["takes_side"] = ""                    # veto already applied above
            src[r.get("source", "not political")] += 1
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(prim)} rows -> {a.out}   sources: {dict(src)}")


if __name__ == "__main__":
    main()
