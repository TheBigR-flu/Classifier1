"""RESCUE: second political look at LOW-TEXT videos the first check rejected (drafted by Claude, Dec 5 2026).

    py rescue.py human_train.jsonl results\\pipeline_v4tac_tune.jsonl --ids gold_tune.txt --rescue-prompt prompts\\p4_v5rescue.txt
                 --stance-prompt prompts\\p6_v4tac.txt --creator-table creator_table.json --out results\\pipeline_v5rescue_raw_tune.jsonl

Eligible: political = 0, under 60 characters of real content, and at least one clue (a political hashtag or
search term, or a creator whose OTHER coded videos include a partisan one). Rescued videos get the stance step.
Then run cascade.py on the output.
"""
import argparse, json, re, requests
import pipeline_v5 as P
import llm_label as L

CLUES = r"#?\b(politics?|political|trump|maga|democrats?|republicans?|gop|liberals?|conservatives?|ice|deport\w*|immigra\w*|" \
        r"election|vote|voting|biden|kamala|harris|newsom|mamdani|vance|congress|senate|government|tariffs?|abortion|" \
        r"prolife|pro-life|prochoice|gaza|palestine|israel|protest\w*|nokings|leftists?|socialis\w*|communis\w*|" \
        r"patriot\w*|2a|guns?|whitehouse|white house|president|policy|supreme court|doge|epstein|charlie ?kirk)\b"


def content(t):
    keep = []
    for line in t.split("\n"):
        m = re.match(r"\s*([A-Za-z -]+):\s*(.*)", line)
        if m and m.group(1) in ("Description", "On-screen text", "Spoken"):
            keep.append(re.sub(r"#\S+", "", m.group(2)))
    return " ".join(keep).strip()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("pred")
    ap.add_argument("--ids"); ap.add_argument("--rescue-prompt", required=True); ap.add_argument("--stance-prompt", required=True)
    ap.add_argument("--creator-table"); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen2.5:7b-instruct", help="model for the political second look")
    ap.add_argument("--stance-model", help="model for the stance step (default: same as --model)")
    ap.add_argument("--num-ctx", type=int, default=4096)
    a = ap.parse_args(argv)
    keep = set(re.findall(r"\d{15,}", open(a.ids, encoding="utf-8").read())) if a.ids else None
    text = {r["video_id"]: r["text"] for r in P.read_jsonl(a.input)}
    pred = [r for r in P.read_jsonl(a.pred) if keep is None or r["video_id"] in keep]
    ctab = json.load(open(a.creator_table, encoding="utf-8")) if a.creator_table else {}
    rt, stt = L.load_prompt(a.rescue_prompt), L.load_prompt(a.stance_prompt)
    cache, s = P.Cache("llm_cache.jsonl"), requests.Session()
    n_elig = n_resc = 0
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in pred:
            vid, t = r["video_id"], text.get(r["video_id"], "")
            if r["political"] != "1" and len(content(t)) < 60:
                hist = P.history_line(vid, t, ctab) if ctab else ""
                if re.search(CLUES, t, re.I) or hist:
                    n_elig += 1
                    q = P.llm(s, cache, a.rescue_prompt, rt, vid, hist + t, a.model, a.num_ctx)
                    if q["political"] == "1":
                        n_resc += 1
                        st = P.llm(s, cache, a.stance_prompt, stt, vid, hist + t, a.stance_model or a.model, a.num_ctx)
                        r = dict(r, political="1", llm_political="1", llm_stance=st["stance"] or "Unclear",
                                 stance=st["stance"] or "Unclear", rescued=True, takes_side=st.get("takes_side", ""))
            fh.write(json.dumps(r) + "\n")
    print(f"eligible low-text rejects: {n_elig}; rescued as political: {n_resc}  -> {a.out}")


if __name__ == "__main__":
    main()
