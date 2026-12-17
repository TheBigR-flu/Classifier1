"""v4 answer parsers (drafted by Claude, Dec 5 2026).

Target-attitude (TA) answers: the model lists who the video is about and the creator's attitude toward each.
The CODE decides the side from a party lookup table, so the model never picks a side itself.
Contrastive (CX) answers: the model argues both sides from the video's own words, then gives a verdict.
"""
import json
import re

# Party lookup: who counts as which side in 2025-26 US politics. Lower-case, matched as whole words.
# Extend this table rather than the prompt: it is applied the same way to every video.
REP = ["trump", "donald trump", "donald", "jd vance", "vance", "karoline leavitt", "leavitt", "hegseth", "pete hegseth",
       "rubio", "marco rubio", "rfk", "rfk jr", "desantis", "mtg", "marjorie taylor greene", "mike johnson",
       "brandon gill", "kristi noem", "noem", "stephen miller", "ice", "doge", "maga", "republican", "republicans",
       "gop", "conservative", "conservatives", "the right", "right wing", "right-wing", "tpusa", "turning point",
       "charlie kirk", "kirk", "nick fuentes", "fuentes", "white house", "the administration", "trump administration",
       "fox news", "fox", "project 2025", "ben shapiro", "daily wire", "tariffs"]
DEM = ["biden", "joe biden", "kamala", "kamala harris", "harris", "newsom", "gavin newsom", "aoc", "ocasio-cortez",
       "pelosi", "schumer", "obama", "mamdani", "zohran", "zohran mamdani", "crockett", "jasmine crockett",
       "bernie", "bernie sanders", "walz", "pritzker", "jeffries", "democrat", "democrats", "dems", "democratic party",
       "liberal", "liberals", "the left", "left wing", "left-wing", "leftist", "leftists", "progressive",
       "progressives", "woke", "communism", "communist", "communists", "socialism", "socialist", "socialists",
       "msnbc", "cnn", "antifa", "no kings"]
# v4.1 additions (Dec 5): names the 7B model left unmapped on the tune half, and issue positions coded by
# which side DEFENDS them (criticizing "billionaires" puts the creator on the Democratic side).
REP += ["authoritarian right", "far right", "far-right", "maga supporters", "maga republicans", "republican party",
        "elon musk", "musk", "speaker johnson", "lindsey graham", "ted cruz", "tucker carlson", "candace owens",
        "matt walsh", "steve bannon", "bannon",
        "pro-life", "billionaires", "rich people", "the rich", "capitalism", "corporations", "tax cuts", "gun rights",
        "second amendment", "border wall", "deportations", "mass deportation", "christian nationalism"]
DEM += ["dnc", "far left", "far-left", "anti-fascist", "antifascist", "hochul", "kathy hochul", "josh shapiro",
        "governor shapiro", "dean withers", "haley stevens", "abdul el-sayed", "the squad", "ilhan omar", "tlaib",
        "elizabeth warren", "warren",
        "abortion", "abortion rights", "late-term abortions", "pro-choice", "immigrants", "illegal aliens",
        "illegal immigrants", "undocumented immigrants", "migrants", "refugees", "trans rights", "lgbtq", "dei",
        "unions", "working class", "medicare for all", "gun control"]
PARTY = {**{k: "R" for k in REP}, **{k: "D" for k in DEM}}


def party_of(name, model_party=""):
    n = re.sub(r"[^a-z0-9 \-]", "", str(name).lower()).strip()
    n = re.sub(r"^(the )?(former )?(president|vice president|vp|governor|gov|senator|sen|rep|speaker) ", "", n)
    if n in PARTY:
        return PARTY[n]
    for k, v in sorted(PARTY.items(), key=lambda kv: -len(kv[0])):     # longest whole-word match inside the name
        if re.search(r"\b" + re.escape(k) + r"\b", n):
            return v
    mp = str(model_party).strip().lower()
    return "R" if mp.startswith("rep") else ("D" if mp.startswith("dem") else "")


def _json(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except ValueError:
        return {}


def _conf(d):
    try:
        return int(d.get("confidence"))
    except (TypeError, ValueError):
        return None


def label(side, attack):
    """side 'R'/'D' = which party the creator is on; attack = the video mainly attacks the other party."""
    if side == "R":
        return "Anti Democrat" if attack else "Pro Republican"
    return "Anti Republican" if attack else "Pro Democrat"


def parse_targets(raw):
    d = _json(raw)
    if "targets" not in d and "takes_side" not in d:
        return "", {}
    ts = str(d.get("takes_side", "yes")).strip().lower()
    info = {"takes_side": ts, "confidence": _conf(d), "targets": d.get("targets", [])}
    if ts.startswith("not"):
        return "not political", info
    score, neg_r, neg_d, pos_r, pos_d, known = 0, 0, 0, 0, 0, 0
    for t in d.get("targets") or []:
        if not isinstance(t, dict):
            continue
        p = party_of(t.get("name", ""), t.get("party", ""))
        att = str(t.get("attitude", "")).strip().lower()
        sign = 1 if att.startswith("pos") else (-1 if att.startswith("neg") else 0)
        if not p:
            continue
        known += 1
        score += sign * (1 if p == "R" else -1)
        neg_r += p == "R" and sign < 0; neg_d += p == "D" and sign < 0
        pos_r += p == "R" and sign > 0; pos_d += p == "D" and sign > 0
    info["score"] = score
    if ts == "no" and score == 0:          # v4.1: clear target attitudes beat a "takes no side" answer
        return "Neutral", info
    if score > 0:                                       # pro-R / anti-D overall
        return label("R", neg_d > 0), info
    if score < 0:
        return label("D", neg_r > 0), info
    if neg_r and neg_d and not (pos_r or pos_d):        # attacks both parties
        return "Neutral", info
    return ("Unclear" if ts == "yes" else "Neutral"), info


def parse_contrast(raw):
    d = _json(raw)
    if "verdict" not in d:
        return "", {}
    v = str(d.get("verdict", "")).strip().lower()
    mode = str(d.get("mode", "")).strip().lower()
    info = {"verdict": v, "mode": mode, "confidence": _conf(d)}
    if v.startswith("not"):
        return "not political", info
    if v.startswith("dem"):
        return label("D", mode != "praise"), info
    if v.startswith("rep"):
        return label("R", mode != "praise"), info
    if v == "neither":
        return "Neutral", info
    return "Unclear", info


def parse_scale(raw, reversed_scale=False):
    """SCALE: lean -3..+3. Copy A: + = Republican side; copy B is reversed (+ = Democratic side) and flipped back
    here, so 'lean_score' is always + = Republican. Default cut-points |lean| >= 1; calibrate_scale.py re-cuts."""
    d = _json(raw)
    if "lean" not in d:
        return "", {}
    try:
        x = float(d.get("lean"))
    except (TypeError, ValueError):
        return "Unclear", {"lean_score": None, "confidence": _conf(d)}
    x = -x if reversed_scale else x
    pol = str(d.get("political", "yes")).strip().lower()
    mode = str(d.get("mode", "")).strip().lower()
    info = {"lean_score": x, "mode": mode, "confidence": _conf(d), "takes_side": "not political" if pol.startswith("no") else ""}
    if pol.startswith("no"):
        return "not political", info
    if x >= 1:
        return label("R", mode != "praise"), info
    if x <= -1:
        return label("D", mode != "praise"), info
    return "Neutral", info


STANCE_NAMES = ["Pro Democrat", "Anti Democrat", "Pro Republican", "Anti Republican", "Neutral", "Unclear"]


def parse_label(raw):
    """RETRIEVE: plain stance label in the student's codebook words."""
    d = _json(raw)
    if "code" not in d:
        return "", {}
    c = str(d.get("code", "")).strip()
    info = {"confidence": _conf(d), "takes_side": ""}
    if c.lower().startswith("not"):
        info["takes_side"] = "not political"
        return "not political", info
    for n in STANCE_NAMES:
        if c.lower() == n.lower():
            return n, info
    return "Unclear", info
