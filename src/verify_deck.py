"""List every number on the slides that no pipeline output explains, for manual review."""
import json, re, glob, html
vals = set()
def walk(x):
    if isinstance(x, dict): [walk(v) for v in x.values()]
    elif isinstance(x, list): [walk(v) for v in x]
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        for f in (1, 100, 1e-5, 1e-7, 1e-3, 1e-6):
            v = x * f
            for d in (0, 1, 2, 3): vals.add(round(v, d))
for p in glob.glob("out*/*.json") + glob.glob("site/*.json"):
    try: walk(json.load(open(p)))
    except Exception: pass
d = json.load(open("deck/project/deck.json"))
ids = [s if isinstance(s, str) else s.get("id") for s in d.get("slides", d.get("order", []))]
for sid in ids:
    t = open(f"deck/project/slides/{sid}.html").read()
    t = re.sub(r"<aside>.*?</aside>", " ", t, flags=re.S)  # notes checked by eye
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    miss = []
    for m in re.finditer(r"(?<![\w.])(\d+(?:,\d{2,3})*(?:\.\d+)?)", t):
        s = m.group(1); x = float(s.replace(",", ""))
        if x in vals or x <= 12 and x == int(x) or 2019 <= x <= 2030: continue
        miss.append(t[max(0, m.start()-35):m.end()+12].replace("\n", " ").strip())
    if miss: print(f"\n## {sid}"); [print("  ", " ".join(x.split())) for x in miss]
