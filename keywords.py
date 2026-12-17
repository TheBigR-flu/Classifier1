"""Keyword rules for political flagging and topic tagging (adapted for 2026 feeds).

Base: the topic keyword table the user supplied (2024 election topics). VERIFY WHICH PAPER IT
COMES FROM before citing (Biswas, Javadian Sabet & Lin 2025 Appendix C, or Ibrahim et al.).

Three uses:
  STRONG    specific terms that rarely appear outside politics -> "likely political" flag
  TOPICS    the original topic lists (many generic words) -> tag topics ON videos already political
  ADJACENT  gender / manosphere terms -> "possibly politically adjacent" flag

Generic words from the original table ('win', 'women', 'black', 'god', 'work', 'price', ...) are
fine for tagging topics inside political videos but flag far too many ordinary videos on a
general feed, so they are NOT in STRONG.

    import keywords
    keywords.flags("Description: ... #maga ...")
    # {'political': True, 'strong_hits': ['maga'], 'topics': ['MAGA'], 'adjacent_hits': []}
"""
import re

# ---- 1. Strong political terms (any one hit -> likely political) --------------------------
STRONG = [
    # people (add current figures yourself as they come up in coding)
    "trump", "biden", "kamala", "harris", "vance", "walz", "obama", "pelosi", "aoc", "desantis",
    "newsom", "rfk", "netanyahu", "zelensky", "putin",
    # parties / ideology labels
    "democrat", "democrats", "democratic party", "republican", "republicans", "gop", "maga",
    "make america great again", "liberals", "conservatives", "leftist", "leftists", "socialism",
    "socialist", "communism", "fascism", "fascist", "nazi", "nazis", "woke",
    # institutions / process
    "congress", "senate", "senator", "congressman", "congresswoman", "supreme court", "white house",
    "president", "presidential", "governor", "election", "elections", "midterms", "midterm",
    "ballot", "voter", "voters", "voting", "campaign", "impeachment", "impeached", "executive order",
    "legislation", "bill passed", "doj", "fema", "ice raid", "ice agents", "deportation", "deported",
    # issues (specific wording only)
    "abortion", "roe v wade", "roe", "pro-life", "pro-choice", "planned parenthood",
    "gun control", "second amendment", "2a", "gun laws", "nra",
    "immigration", "immigrants", "migrants", "asylum", "border wall", "illegal immigrants", "sanctuary city",
    "tariff", "tariffs", "inflation", "minimum wage", "medicare", "medicaid", "obamacare", "social security",
    "project 2025", "january 6th", "jan 6", "insurrection",
    "gaza", "hamas", "palestine", "palestinian", "free palestine", "ceasefire", "genocide", "israel",
    "ukraine", "nato",
    "black lives matter", "blm", "racism", "systemic racism", "dei", "affirmative action",
    "lgbtq", "transgender", "trans rights", "gay marriage",
    "epstein", "epstein files",
    "flock cameras", "flock safety", "phone ban", "phone law", "book ban", "book bans",
    "labor union", "unions", "union strike",
]

# ---- 2. Topic lists (original table; use to tag videos already coded/predicted political) ---
TOPICS = {
    "Abortion": ["supreme", "court", "roe", "abortion", "women", "wade", "pregnant", "ban", "pregnancy", "ivf",
                 "woman", "care", "doctors", "trimester", "reproductive", "birth", "women's", "health", "pro-life"],
    "Afghanistan": ["taliban", "afghanistan", "talibans", "afghan"],
    "Antisemitism": ["students", "jewish", "israel", "jews", "university", "antisemitism", "protesters", "antisemitic"],
    "Economic Issues": ["tax", "taxes", "pay", "medicare", "money", "debt", "jobs", "economy", "inflation", "wages",
                        "unemployment", "economic", "growth", "record", "oil", "gas", "prices", "opec", "barrels",
                        "market", "price", "middle class", "corporations", "dollars", "savings", "tax policy",
                        "tax breaks", "tariff", "tariffs"],
    "Elections": ["win", "vote", "voters", "votes", "debate", "debates", "candidate", "ballot", "election",
                  "elections", "seats", "states", "democracy", "midterms", "midterm", "2026"],
    "Election Fraud": ["election", "fraud", "rigged"],
    "Gun": ["rifle", "shooter", "gunman", "ak47", "shots", "gun", "guns", "weapons", "assault", "ban", "school",
            "gun violence", "gun control", "gun laws", "shooting"],
    "Immigration": ["border", "security", "secure", "immigration", "asylum", "migrants", "deport", "noncitizen",
                    "deportable", "homeland", "immigrants", "illegal", "sanctuary", "alien", "cartels", "mexico",
                    "haitian", "ice", "deportation"],
    "Impeachment": ["impeached", "impeachment", "impeachable"],
    "Israel/Gaza": ["israel", "war", "gaza", "rockets", "hamas", "palestine", "hostages", "palestinian",
                    "netanyahu", "genocide", "rafah", "israeli", "iran"],
    "January 6": ["insurrection", "traitor", "capitol", "riots", "january 6th", "jan 6"],
    "Labor": ["wages", "labor", "overtime", "union", "unions", "workers", "pensions", "working class", "strike",
              "labor market"],
    "MAGA": ["maga", "make america great", "make america great again"],
    "Nazi/Fascism": ["nazi", "nazis", "fascism", "fascist"],
    "Obama": ["obama", "obamacare"],
    "Project 2025": ["2025 project", "project 2025"],
    "Racism": ["black", "slaves", "indigenous", "racism", "race", "latinos", "latino", "racist", "blm",
               "black lives matter", "african-american"],
    "Religion": ["easter", "christians", "christian", "bible", "god", "jesus", "lord", "christ", "pray", "bless",
                 "antichrist", "hallelujah", "church"],
    "Socialism": ["socialism", "socialist", "communism", "communist"],
    "Ukraine/Russia": ["nato", "ukraine", "russia", "putin", "zelensky", "russian", "pentagon"],
    # 2026 additions from the user's own coding notes
    "Epstein": ["epstein", "epstein files", "maxwell"],
    "LGBTQ+": ["gay", "lesbian", "lgbtq", "transgender", "trans", "pride", "queer"],
    "Surveillance/Tech policy": ["flock", "surveillance", "license plate", "phone ban", "phone law", "ai regulation",
                                 "tiktok ban"],
    "China": ["china", "chinese", "ccp", "taiwan"],
}

# ---- 3. Gender / manosphere (politically adjacent) --------------------------------------------
ADJACENT = {
    "anti-women/manosphere": ["alpha male", "sigma male", "high value man", "high value men", "hypergamy",
                              "black pill", "blackpill", "red pill", "redpill", "incel", "andrew tate", "body count",
                              "modern women", "modern woman", "tradwife", "women belong", "female nature"],
    "anti-men": ["men are trash", "all men", "misandry", "4b movement", "4b", "male loneliness epidemic",
                 "men ain't", "boysober", "decentering men"],
    "gender, general": ["feminism", "feminist", "misogyny", "misogynist", "misogynistic", "patriarchy",
                        "gender roles", "toxic masculinity", "manosphere"],
}


def _rx(terms):
    terms = sorted(set(t.lower() for t in terms), key=len, reverse=True)
    return re.compile(r"(?<![\w#])#?(" + "|".join(re.escape(t) for t in terms) + r")(?![\w])", re.I)


_STRONG_RX = _rx(STRONG)
_TOPIC_RX = {k: _rx(v) for k, v in TOPICS.items()}
_ADJ_RX = {k: _rx(v) for k, v in ADJACENT.items()}


def _hits(rx, text):
    return sorted({m.group(1).lower() for m in rx.finditer(text or "")})


def flags(text):
    strong = _hits(_STRONG_RX, text)
    adj = {k: _hits(r, text) for k, r in _ADJ_RX.items()}
    return {
        "political": bool(strong),
        "strong_hits": strong,
        "topics": [k for k, r in _TOPIC_RX.items() if r.search(text or "")] if strong else [],
        "adjacent": [k for k, v in adj.items() if v],
        "adjacent_hits": sorted({h for v in adj.values() for h in v}),
    }
