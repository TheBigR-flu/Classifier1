"""Label videos with a local LLM (Ollama) using your codebook prompt.

Setup (laptop, once):
  1. Install Ollama from ollama.com, then in cmd:  ollama pull qwen2.5:7b-instruct
  2. py -m pip install requests
Run:
  py llm_label.py INPUT.jsonl OUTPUT.jsonl --limit 20          # test first
  py llm_label.py ibrahim_train_v3.jsonl llm_ibrahim.jsonl      # full run (resumable)

INPUT  : any .jsonl with "video_id" and "text" (training files, scrape.py output, slim files)
PROMPT : codebook_prompt.txt in this folder; {VIDEO} is replaced by the video's text
OUTPUT : one line per video: {"video_id", "political", "stance", "confidence", "raw", "model", "seconds"}

Options:
  --model NAME           Ollama model (default qwen2.5:7b-instruct)
  --only-ids FILE        only label IDs listed in FILE (e.g. videos the TF-IDF model flagged)
  --max-chars N          cut each video's text to N characters (default 2500)
  --num-ctx N            model context size (default 2048; lower uses less GPU memory)
"""
import argparse
import json
import os
import re
import sys
import time

STANCES = {"Pro Democrat", "Anti Democrat", "Pro Republican", "Anti Republican", "Neutral", "Unclear", "none"}
ID_RE = re.compile(r"(?<!\d)(\d{15,25})(?!\d)")
URL = "http://localhost:11434/api/generate"


def load_prompt(path):
    with open(path, encoding="utf-8") as fh:
        p = fh.read()
    if "{VIDEO}" not in p:
        raise SystemExit("codebook_prompt.txt must contain {VIDEO}")
    return p


ADJ_TYPES = ["Gender: anti-men", "Gender: anti-women/manosphere", "Gender: no hostility", "Crime", "Other adjacent"]


def parse(answer, with_adjacent=False):
    """Pull political/stance/confidence (and adjacent_type) out of the model's reply; tolerate extra text."""
    m = re.search(r"\{.*\}", answer or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        d = {}
    pol = str(d.get("political", "")).strip().lower()
    pol = {"yes": "1", "no": "0", "adjacent": "adjacent"}.get(pol, "")
    st = str(d.get("stance", "")).strip()
    st = next((s for s in STANCES if s.lower() == st.lower()), "")
    if pol != "1":
        st = "none" if pol else st
    try:
        conf = int(d.get("confidence"))
    except (TypeError, ValueError):
        conf = None
    if not with_adjacent:
        return pol, st, conf
    at = str(d.get("adjacent_type", "")).strip().lower()
    at = next((a for a in ADJ_TYPES if a.lower() == at or a.lower().split(": ")[-1] == at), "")
    if pol == "adjacent" and not at:
        at = "Other adjacent"
    if pol != "adjacent":
        at = ""
    return pol, st, conf, at


def ask(session, model, prompt, timeout=120, num_ctx=2048):
    r = session.post(URL, json={"model": model, "prompt": prompt, "stream": False, "format": "json",
                                "options": {"temperature": 0, "num_predict": 60, "num_ctx": num_ctx}},
                     timeout=timeout)
    r.raise_for_status()
    return r.json().get("response", "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--prompt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "codebook_prompt.txt"))
    ap.add_argument("--only-ids")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=2500)
    ap.add_argument("--num-ctx", type=int, default=2048, help="context size; smaller fits a small GPU better")
    a = ap.parse_args(argv)

    import requests
    template = load_prompt(a.prompt)
    keep = None
    if a.only_ids:
        with open(a.only_ids, encoding="utf-8-sig") as fh:
            keep = set(ID_RE.findall(fh.read()))
    done = set()
    if os.path.exists(a.output):
        with open(a.output, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("political"):
                    done.add(r["video_id"])
    todo = []
    with open(a.input, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            v, t = str(r.get("video_id", "")), r.get("text")
            if v and t and v not in done and (keep is None or v in keep):
                todo.append((v, t))
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(done)} already labeled, {len(todo)} to label with {a.model}")

    s = requests.Session()
    t_start, counts = time.time(), {}
    with open(a.output, "a", encoding="utf-8") as out:
        for n, (vid, text) in enumerate(todo, 1):
            t0 = time.time()
            try:
                raw = ask(s, a.model, template.replace("{VIDEO}", text[:a.max_chars]), num_ctx=a.num_ctx)
            except Exception as e:
                print(f"STOPPED at {vid}: {type(e).__name__}: {e}. Is Ollama running? Rerun to resume.")
                break
            pol, st, conf, at = parse(raw, with_adjacent=True)
            out.write(json.dumps({"video_id": vid, "political": pol, "stance": st, "adjacent_type": at, "confidence": conf,
                                  "raw": raw, "model": a.model, "seconds": round(time.time() - t0, 2)},
                                 ensure_ascii=False) + "\n")
            out.flush()
            key = pol or "unparsed"
            counts[key] = counts.get(key, 0) + 1
            if n % 25 == 0 or n == len(todo):
                rate = (time.time() - t_start) / n
                print(f"  {n}/{len(todo)}  {counts}  {rate:.1f}s/video  ~{(len(todo) - n) * rate / 3600:.1f}h left",
                      flush=True)
    print("done:", counts)


if __name__ == "__main__":
    main()
