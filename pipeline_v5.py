"""v5 (Dec 5): SCALE (lean -3..+3, A/B reversed), RETRIEVE (nearest hand-coded tune videos as examples).
v4 (Dec 5): target-attitude (TA/TAC) and contrastive (CX) stance prompts, creator history line.
v3b (Dec 3): creator-side stance prompt in two party orders (A/B), optional --veto.
v3 (Dec 3): two-step stance prompt (attacks/supports -> fixed rule), blank stance -> Unclear, 3-way lean score.

Full labeling pipeline: TF-IDF filter -> LLM political check -> LLM stance, with an agreement flag.

  1. TF-IDF political probability for every video. A video goes on to the LLM if it scores >= --gate (default 0.2)
     OR keywords.py finds gender/manosphere terms (so adjacent videos are not filtered out).
  2. LLM with the political prompt (default prompts/p4_reason_first.txt) on videos that pass the gate.
  3. LLM with the stance prompt (default prompts/p6_sides_no_sarcasm.txt) on videos the LLM calls political.
  4. TF-IDF stance as a second opinion: agree -> confident; disagree -> flagged "uncertain".

Setup (laptop, once):  py -m pip install scikit-learn requests      (Ollama running)

Run on Ibrahim's videos (TF-IDF uses out-of-fold predictions, so scores are honest):
    py pipeline_v3.py ibrahim_train_v3.jsonl pipeline_ibrahim.jsonl --labels ibrahim_labels.csv --crossfit
Run on new videos (e.g. donor or your own; TF-IDF trained on all of Ibrahim):
    py pipeline_v3.py my_videos.jsonl pipeline_mine.jsonl

Resumable: LLM answers are cached in llm_cache.jsonl, so a rerun skips finished calls.
Output, one line per video:
  video_id, tfidf_prob, tfidf_stance, llm_political, llm_stance, political (1/0/adjacent), stance, agree, confidence
With --labels, prints scores (tuning videos in tune_dev_150.txt reported separately).
"""
import argparse
import csv
import json
import os
import re
import time

import keywords
import llm_label as L
import v4_parsers as V4

TRAIN = "ibrahim_train_v3.jsonl"
LABELS = "ibrahim_labels.csv"
LEAN = {"Pro Democrat": "left", "Anti Republican": "left", "Pro Republican": "right", "Anti Democrat": "right"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def creator(t):
    for line in (t or "").split("\n"):
        if line.startswith("Creator: "):
            return line.split()[1]
    return "unknown"


def tfidf(train_rows, labels, predict_rows, crossfit):
    """Return {vid: (prob_political, stance)} for predict_rows."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import StratifiedGroupKFold

    mk = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                               LogisticRegression(max_iter=3000, class_weight="balanced"))
    t1 = [(r["video_id"], r["text"], int(labels[r["video_id"]]["political"])) for r in train_rows
          if labels.get(r["video_id"], {}).get("political") in ("0", "1")]
    t2 = [(v, t, labels[v]["stance"]) for v, t, y in t1 if y == 1]
    out = {}
    if not crossfit:
        m1 = mk().fit([t for _, t, _ in t1], [y for _, _, y in t1])
        m2 = mk().fit([t for _, t, _ in t2], [y for _, _, y in t2])
        texts = [r["text"] for r in predict_rows]
        for r, p, s in zip(predict_rows, m1.predict_proba(texts)[:, 1], m2.predict(texts)):
            out[r["video_id"]] = (float(p), s)
        return out
    # out-of-fold: every video is scored by models that never saw it or its creator
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    ids = [v for v, _, _ in t1]
    X = [t for _, t, _ in t1]
    y = [yy for _, _, yy in t1]
    g = [creator(t) for t in X]
    stance_of = {v: s for v, _, s in t2}
    for k, (tr, te) in enumerate(cv.split(X, y, g), 1):
        m1 = mk().fit([X[i] for i in tr], [y[i] for i in tr])
        tr2 = [i for i in tr if ids[i] in stance_of]
        m2 = mk().fit([X[i] for i in tr2], [stance_of[ids[i]] for i in tr2])
        te_x = [X[i] for i in te]
        for i, p, s in zip(te, m1.predict_proba(te_x)[:, 1], m2.predict(te_x)):
            out[ids[i]] = (float(p), s)
        print(f"  TF-IDF fold {k}/5 done", flush=True)
    return out


PARTY = {"democrats": "Democrat", "democrat": "Democrat", "democratic": "Democrat", "dems": "Democrat",
         "republicans": "Republican", "republican": "Republican", "gop": "Republican"}


def sides_to_stance(attacks, supports, clear):
    """v3 two-step stance: fixed rule from (attacks, supports, clear) to a label. Tie-break: the attack wins."""
    att, sup = PARTY.get(str(attacks).strip().lower(), str(attacks).strip().lower()), \
        PARTY.get(str(supports).strip().lower(), str(supports).strip().lower())
    if str(clear).strip().lower() == "no":
        return "Unclear"
    if att in ("Democrat", "Republican"):
        return f"Anti {att}"
    if att == "both":
        return "Neutral"
    if sup in ("Democrat", "Republican"):
        return f"Pro {sup}"
    if att == "neither" and sup in ("neither", "both"):
        return "Neutral"
    return "Unclear"          # model gave something unreadable


def parse_sides(raw):
    import re
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        d = {}
    if "attacks" not in d and "supports" not in d:
        return "", {}
    try:
        conf = int(d.get("confidence"))
    except (TypeError, ValueError):
        conf = None
    return sides_to_stance(d.get("attacks", ""), d.get("supports", ""), d.get("clear", "yes")), \
        {"attacks": d.get("attacks", ""), "supports": d.get("supports", ""), "clear": d.get("clear", ""), "confidence": conf}


def side_to_stance(side, mode):
    """v3b creator-side stance. Attack (or both) -> Anti the OTHER party; praise -> Pro own party."""
    side, mode = str(side).strip().lower(), str(mode).strip().lower()
    if side == "not political":
        return "not political"
    if side in ("neither",):
        return "Neutral"
    if side.startswith("democrat"):
        return "Pro Democrat" if mode == "praise" else "Anti Republican"
    if side.startswith("republican"):
        return "Pro Republican" if mode == "praise" else "Anti Democrat"
    return "Unclear"          # "unclear" or unreadable


def parse_side(raw):
    import re
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        d = {}
    if "side" not in d:
        return "", {}
    try:
        conf = int(d.get("confidence"))
    except (TypeError, ValueError):
        conf = None
    return side_to_stance(d.get("side", ""), d.get("mode", "")), \
        {"side": d.get("side", ""), "mode": d.get("mode", ""), "confidence": conf}


class Cache:
    def __init__(self, path):
        self.path, self.d = path, {}
        if os.path.exists(path):
            for r in read_jsonl(path):
                if r.get("political"):
                    self.d[(r["prompt"], r["video_id"])] = r

    def get(self, prompt, vid):
        return self.d.get((prompt, vid))

    def put(self, rec):
        self.d[(rec["prompt"], rec["video_id"])] = rec
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def llm(session, cache, prompt_path, template, vid, text, model, num_ctx):
    name = os.path.splitext(os.path.basename(prompt_path))[0]
    hit = cache.get(name, vid)
    if hit:
        return hit
    long = '"targets"' in template or '"verdict"' in template
    num_predict = 450 if long else (200 if '"reason"' in template else 60)
    t0 = time.time()
    r = session.post(L.URL, json={"model": model, "prompt": template.replace("{VIDEO}", text[:2500]), "stream": False,
                                  "format": "json",
                                  "options": {"temperature": 0, "num_predict": num_predict, "num_ctx": num_ctx}},
                     timeout=180)
    r.raise_for_status()
    raw = r.json().get("response", "")
    sides = {}
    if '"lean"' in template:                          # v5 SCALE
        st, sides = V4.parse_scale(raw, "SCALE_REVERSED" in template)
        pol, conf, at = ("1" if st else ""), sides.get("confidence"), ""
    elif '"code"' in template:                        # v5 RETRIEVE
        st, sides = V4.parse_label(raw)
        pol, conf, at = ("1" if st else ""), sides.get("confidence"), ""
    elif '"targets"' in template:                     # v4 target-attitude
        st, sides = V4.parse_targets(raw)
        pol, conf, at = ("1" if st else ""), sides.get("confidence"), ""
    elif '"verdict"' in template:                     # v4 contrastive
        st, sides = V4.parse_contrast(raw)
        pol, conf, at = ("1" if st else ""), sides.get("confidence"), ""
    elif '"side"' in template:                          # v3b creator-side stance prompt
        st, sides = parse_side(raw)
        pol, conf, at = ("1" if st else ""), sides.get("confidence"), ""
    elif '"attacks"' in template:                     # v3 two-step stance prompt
        st, sides = parse_sides(raw)
        pol, conf, at = ("1" if st else ""), sides.get("confidence"), ""
    else:
        pol, st, conf, at = L.parse(raw, with_adjacent=True)
    rec = {"prompt": name, "video_id": vid, "political": pol, "stance": st, "adjacent_type": at,
           "confidence": conf, "raw": raw, **{k: v for k, v in sides.items() if k != "confidence"},
           "model": model, "seconds": round(time.time() - t0, 2)}
    if pol:
        cache.put(rec)
    return rec


def f1(pairs):
    labels = sorted({t for t, _ in pairs})
    out = []
    for c in labels:
        tp = sum(t == c and p == c for t, p in pairs)
        fp = sum(t != c and p == c for t, p in pairs)
        fn = sum(t == c and p != c for t, p in pairs)
        pr, rc = (tp / (tp + fp) if tp + fp else 0), (tp / (tp + fn) if tp + fn else 0)
        out.append((c, 2 * pr * rc / (pr + rc) if pr + rc else 0, rc))
    return out


def report(rows, labels, dev):
    def block(name, keep):
        sel = [r for r in rows if keep(r["video_id"]) and labels.get(r["video_id"], {}).get("political") in ("0", "1")]
        if not sel:
            return
        pol = [(labels[r["video_id"]]["political"], "1" if r["political"] == "1" else "0") for r in sel]
        pf = f1(pol)
        st = [(labels[r["video_id"]]["stance"], r["stance"]) for r in sel
              if labels[r["video_id"]]["political"] == "1" and r["political"] == "1"]
        sf = f1(st)
        ln = f1([(LEAN.get(t, "neutral"), LEAN.get(p, "neutral")) for t, p in st])
        ag = [r for r in sel if r["political"] == "1" and labels[r["video_id"]]["political"] == "1"]
        acc = lambda L_: sum(labels[r["video_id"]]["stance"] == r["stance"] for r in L_) / max(1, len(L_))
        a1 = [r for r in ag if r["agree"]]
        a0 = [r for r in ag if not r["agree"]]
        print(f"\n== {name}: {len(sel)} videos")
        print(f"political F1 (macro) {sum(x[1] for x in pf) / len(pf):.3f}   political recall "
              f"{dict((c, rc) for c, _, rc in pf).get('1', 0):.3f}")
        print(f"stance macro F1 {sum(x[1] for x in sf) / max(1, len(sf)):.3f}   "
              f"right recall {dict((c, rc) for c, _, rc in ln).get('right', 0):.3f}   "
              f"left recall {dict((c, rc) for c, _, rc in ln).get('left', 0):.3f}")
        print(f"agree {len(a1)}/{len(ag)} -> accuracy {acc(a1):.3f}; disagree -> accuracy {acc(a0):.3f}")
        for c, f, rc in sf:
            print(f"   {c:16} F1 {f:.3f}  recall {rc:.3f}")
        side = lambda pol, st: LEAN.get(st, "other") if pol == "1" else "other"
        lw = f1([(side(labels[r["video_id"]]["political"], labels[r["video_id"]]["stance"]),
                  side(r["political"], r["stance"])) for r in sel])
        print("3-way lean on ALL videos (left / right / other incl. non-political):  macro F1 "
              f"{sum(x[1] for x in lw) / len(lw):.3f}  " + "  ".join(f"{c} recall {rc:.3f}" for c, _, rc in lw))

    adj = [r for r in rows if r["political"] == "adjacent"]
    if adj:
        from collections import Counter
        print(f"\nadjacent videos: {len(adj)}  " + str(dict(Counter(r["adjacent_type"] for r in adj))))
        print("(Ibrahim has no adjacent labels; check adjacent accuracy against your own hand codes.)")
    block("ALL", lambda v: True)
    block("TUNING SET (prompts were tuned on these; do not report)", lambda v: v in dev)
    block("NOT USED FOR TUNING (report these)", lambda v: v not in dev)


class Retriever:
    """RETRIEVE: the k most similar hand-coded political videos from the pool (TF-IDF cosine), never the video itself."""
    LEAN_WORDS = {"Pro Democrat": "Pro Democrat", "Anti Democrat": "Anti Democrat", "Pro Republican": "Pro Republican",
                  "Anti Republican": "Anti Republican", "Neutral": "Neutral", "Unclear": "Unclear"}

    def __init__(self, gold_path, pool_path, k):
        from sklearn.feature_extraction.text import TfidfVectorizer
        keep = set(re.findall(r"\d{15,}", open(pool_path, encoding="utf-8").read()))
        self.rows = [r for r in read_jsonl(gold_path) if r["video_id"] in keep and r.get("political") == "1"]
        self.vec = TfidfVectorizer(sublinear_tf=True, min_df=1, ngram_range=(1, 2), max_features=50000)
        self.X = self.vec.fit_transform([r["text"] for r in self.rows])
        self.k = k

    def block(self, vid, text):
        sims = (self.X @ self.vec.transform([text]).T).toarray().ravel()
        order = [i for i in sims.argsort()[::-1] if self.rows[i]["video_id"] != vid][: self.k]
        out = []
        for i in order:
            r = self.rows[i]
            snippet = re.sub(r"\s+", " ", r["text"])[:350]
            out.append(f"Video: {snippet}\nStudent's code: {self.LEAN_WORDS.get(r['stance'], 'Unclear')}")
        return "\n\n".join(out)


def history_line(vid, text, ctab):
    """'Creator history' line from hand codes of the creator's OTHER videos (never the video itself)."""
    m = re.search(r"Creator: @(\S+)", text)
    if not m:
        return ""
    others = {k: v for k, v in ctab.get(m.group(1).lower(), {}).items() if k != vid}
    c = {x: sum(1 for v in others.values() if v == x) for x in ("left", "right", "neutral")}
    if c["left"] + c["right"] == 0:
        return ""
    return (f"Creator history (hand-coded, this creator's other videos in the study): {c['left']} left-leaning, "
            f"{c['right']} right-leaning, {c['neutral']} neutral.\n")


class _Done(Exception):
    pass


def stance_prompt_for(vid, a, t_a, t_b):
    """Copy A for even ids, copy B for odd ids (party order flipped) when --stance-prompt-b is given."""
    if a.stance_prompt_b and int(vid) % 2:
        return a.stance_prompt_b, t_b
    return a.stance_prompt, t_a


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--labels", help="labels csv for scoring (e.g. ibrahim_labels.csv)")
    ap.add_argument("--crossfit", action="store_true", help="input is the TF-IDF training set: use out-of-fold scores")
    ap.add_argument("--gate", type=float, default=0.2)
    ap.add_argument("--pol-prompt", default=os.path.join("prompts", "p4_reason_first_adj.txt"))
    ap.add_argument("--stance-prompt", default=os.path.join("prompts", "p6_sides_no_sarcasm_adj.txt"))
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--num-ctx", type=int, default=2048)
    ap.add_argument("--stance-num-ctx", type=int, default=4096,
                    help="context for the stance step; the v3c prompt alone is ~2,100 tokens, so 2048 would cut it off")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", help="txt of video ids/links: TF-IDF still fits on all input, LLM runs only on these")
    ap.add_argument("--stance-prompt-b", help="second copy of the stance prompt (party order flipped); odd ids use it")
    ap.add_argument("--retrieve-pool", help="ids whose HAND CODES may be shown as examples (gold_tune.txt only)")
    ap.add_argument("--retrieve-k", type=int, default=4)
    ap.add_argument("--creator-table", help="creator_table.json from build_creator_table.py (v4-TAC)")
    ap.add_argument("--veto", action="store_true", help="if the stance step says 'not political', set political = 0")
    ap.add_argument("--report-all", action="store_true",
                    help="score every video as held-out (use for fresh_test_350, which shares no ids with tune_dev_150)")
    a = ap.parse_args(argv)

    import requests
    with open(LABELS, newline="", encoding="utf-8-sig") as fh:
        train_labels = {}
        for r in csv.DictReader(fh):
            p = (r["political"] or "").split(".")[0]
            train_labels[r["video_id"]] = {"political": p,
                                           "stance": "Neutral" if r["label"].startswith("Neutral") else r["label"]}
    rows = [r for r in read_jsonl(a.input) if r.get("video_id") and r.get("text")]
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(rows)} videos. Training TF-IDF ...", flush=True)
    tf = tfidf(list(read_jsonl(TRAIN)), train_labels, rows, a.crossfit)
    if a.ids:
        import re
        keep = set(re.findall(r"(\d{15,})", open(a.ids, encoding="utf-8").read()))
        rows = [r for r in rows if r["video_id"] in keep]
        print(f"--ids: LLM limited to {len(rows)} videos", flush=True)
    pol_t, st_t = L.load_prompt(a.pol_prompt), L.load_prompt(a.stance_prompt)
    st_t_b = L.load_prompt(a.stance_prompt_b) if a.stance_prompt_b else None
    ctab = json.load(open(a.creator_table, encoding="utf-8")) if a.creator_table else None
    retr = Retriever(a.input, a.retrieve_pool, a.retrieve_k) if a.retrieve_pool else None
    cache = Cache("llm_cache.jsonl")
    s = requests.Session()
    out_rows, t0 = [], time.time()
    kw_adj = {r["video_id"]: keywords.flags(r["text"])["adjacent"] for r in rows}
    passes = lambda v: tf.get(v, (0, ""))[0] >= a.gate or bool(kw_adj.get(v))
    gated = sum(1 for r in rows if passes(r["video_id"]))
    print(f"{gated} of {len(rows)} pass the gate (TF-IDF >= {a.gate} or gender keywords); running the LLM on those",
          flush=True)
    done_llm = 0
    for n, r in enumerate(rows, 1):
        vid, text = r["video_id"], r["text"]
        prob, tst = tf.get(vid, (None, ""))
        rec = {"video_id": vid, "tfidf_prob": prob, "tfidf_stance": tst, "keyword_adjacent": kw_adj.get(vid, []),
               "llm_political": "", "llm_stance": "", "political": "0", "stance": "none", "adjacent_type": "",
               "agree": False, "confidence": None}
        if passes(vid):
            try:
                p = llm(s, cache, a.pol_prompt, pol_t, vid, text, a.model, a.num_ctx)
                rec["llm_political"] = p["political"]
                rec["political"] = p["political"] or "0"
                rec["adjacent_type"] = p.get("adjacent_type", "")
                if p["political"] == "1":
                    sp, stt = stance_prompt_for(vid, a, st_t, st_t_b)
                    stext = history_line(vid, text, ctab) + text if ctab else text
                    if retr:
                        stt = stt.replace("{EXAMPLES}", retr.block(vid, text))
                    q = llm(s, cache, sp, stt, vid, stext, a.model, a.stance_num_ctx)
                    full = q["stance"]
                    if full in ("", "none", "not political"):     # stance step says not political
                        if a.veto:
                            rec.update({"political": "0", "llm_stance": "", "stance": "none", "vetoed": True})
                            raise _Done
                        full = "Unclear"
                    stance = "Neutral" if full == "Unclear" else full                      # Ibrahim has no Unclear
                    rec.update({"llm_stance": full, "stance": stance, "stance_prompt": os.path.basename(sp),
                                "side": q.get("side", ""), "mode": q.get("mode", ""),
                                "attacks": q.get("attacks", ""), "supports": q.get("supports", ""),
                                "targets": q.get("targets", ""), "takes_side": q.get("takes_side", ""),
                                "verdict": q.get("verdict", ""), "score": q.get("score", ""),
                                "history": bool(ctab and history_line(vid, text, ctab)),
                                "lean_score": q.get("lean_score", ""), "retrieved": bool(retr),
                                "agree": stance == tst, "confidence": q["confidence"]})
            except _Done:
                pass
            except Exception as e:
                print(f"STOPPED at video {n}: {type(e).__name__}: {e}. Is Ollama running? Rerun to resume.")
                break
            done_llm += 1
            if done_llm % 50 == 0:
                rate = (time.time() - t0) / done_llm
                print(f"  {done_llm}/{gated} LLM videos  ~{(gated - done_llm) * rate / 3600:.1f}h left", flush=True)
        out_rows.append(rec)
    with open(a.output, "w", encoding="utf-8") as fh:
        for rec in out_rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(out_rows)} rows -> {a.output}")
    if a.labels:
        dev = set()
        if os.path.exists("tune_dev_150.txt"):
            with open("tune_dev_150.txt") as fh:
                dev = {l.strip() for l in fh if l.strip()}
        report(out_rows, train_labels, set() if a.report_all else dev)


if __name__ == "__main__":
    main()
