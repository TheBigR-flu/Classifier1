"""Readable view of the final classifier on the 200 demo videos (drafted by Claude, Dec 5 2026).
    py demo_view.py demo_200.jsonl results\\demo_final.jsonl
-> results\\demo_results.csv (one row per video) and a summary on screen.
These 200 are NOT hand-coded: this shows the model working, not how accurate it is.
"""
import csv, json, re, sys
from collections import Counter

LEAN = {"Pro Democrat": "left", "Anti Republican": "left", "Pro Republican": "right", "Anti Democrat": "right"}


def read(p):
    return {json.loads(l)["video_id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def reason(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        return json.loads(m.group(0)).get("reason", "") if m else ""
    except ValueError:
        return ""


def main():
    texts, pred = read(sys.argv[1]), read(sys.argv[2])
    raw = {}
    for l in open("llm_cache.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["video_id"] in pred and r.get("prompt") in ("p6_v4tac_14b", "p4_v2", "p4_v5rescue"):
            raw.setdefault(r["video_id"], {})[r["prompt"]] = r.get("raw", "")
    rows = []
    for vid, p in pred.items():
        t = texts[vid]["text"]
        cre = (re.search(r"Creator: @(\S+)", t) or [None, "x"])[1]
        desc = (re.search(r"Description: (.*)", t) or [None, ""])[1][:120]
        pol = p["political"] == "1"
        st = (p.get("llm_stance") or p.get("stance")) if pol else ""
        rr = raw.get(vid, {})
        why = reason(rr.get("p6_v4tac_14b")) if pol else (reason(rr.get("p4_v5rescue")) or reason(rr.get("p4_v2")) or "below the TF-IDF gate")
        rows.append({"link": f"https://www.tiktok.com/@{cre}/video/{vid}", "creator": cre, "description": desc,
                     "political": "yes" if pol else "no", "lean": LEAN.get(st, "neutral/unclear") if pol else "",
                     "stance": st, "decided_by": p.get("source", "") + (" (rescued)" if p.get("rescued") else ""),
                     "model_reason": why})
    rows.sort(key=lambda r: (r["political"] != "yes", r["lean"]))
    with open("results/demo_results.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n, pol = len(rows), [r for r in rows if r["political"] == "yes"]
    c = Counter(r["lean"] for r in pol)
    print(f"\n{n} random uncoded videos from your feed")
    print(f"  political: {len(pol)} ({len(pol) / n:.1%})")
    print(f"     left-leaning {c['left']}, right-leaning {c['right']}, neutral/unclear {c['neutral/unclear']}")
    print(f"  stance labels: {dict(Counter(r['stance'] for r in pol))}")
    print(f"  decided by: {dict(Counter(r['decided_by'] for r in pol))}")
    print("  Reminder: on random feeds the model finds about 1 in 4 political videos (sealed-half recall 0.25, n=24),")
    print(f"  so the true political share is likely higher than {len(pol) / n:.1%}. When it says political, it was right 96% of the time.")
    print("\nPolitical videos:")
    for r in pol:
        print(f"  [{r['lean']:>15} | {r['stance'] or '-':15}] @{r['creator']}: {r['description'][:70]}")
        print(f"        why: {r['model_reason'][:110]}")
    print("\nFull table -> results\\demo_results.csv (open in Excel; links click through)")


if __name__ == "__main__":
    main()
