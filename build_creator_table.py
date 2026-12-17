"""Creator history table for v4-TAC: how each creator's videos were hand-coded.
    py build_creator_table.py human_train.jsonl gold_tune.txt creator_table.json
Only ids in the given list are used (never the sealed test half). The pipeline leaves the video itself out
when it builds a video's history line, so a video never sees its own code.
"""
import json, re, sys
LEAN = {"Pro Democrat": "left", "Anti Republican": "left", "Pro Republican": "right", "Anti Democrat": "right"}
src, ids_path, out = sys.argv[1:4]
keep = set(re.findall(r"\d{15,}", open(ids_path, encoding="utf-8").read()))
table = {}
for line in open(src, encoding="utf-8"):
    r = json.loads(line)
    if r["video_id"] not in keep or r["political"] != "1":
        continue
    m = re.search(r"Creator: @(\S+)", r["text"])
    if m:
        table.setdefault(m.group(1).lower(), {})[r["video_id"]] = LEAN.get(r["stance"], "neutral")
json.dump(table, open(out, "w", encoding="utf-8"), indent=0)
print(f"{len(table)} creators, {sum(len(v) for v in table.values())} coded political videos -> {out}")
