"""Do the conclusions survive our assumptions being wrong?

1. Field ranking: opportunities compete for reps' time by expected gross margin. We redraw every assumed input
   (division margins, service margins, gap recovery, save rate, refresh win rate) many times and check how much
   of the field list stays the same.
2. Break-even range: read from pilot.json (costs from published prices).

Usage: python sensitivity.py ../out
"""
import json, sys
import numpy as np
from catalog import CATEGORIES, MARGIN, SERVICE_MARGIN

O = sys.argv[1]
rng = np.random.default_rng(11)
opps = json.load(open(f"{O}/opportunities.json"))["opps"]
FIXED_IS = ("Expected value under", "Low-risk renewal")
elig = [o for o in opps if not o["routing_rule"].startswith(FIXED_IS)]
n_field = sum(o["owner"] != "IS" for o in elig)
RATE_KIND = {"Volume upsell": "recovery", "Refresh": "refresh", "Retention": "save"}
BASE_RATE = dict(recovery=0.20, save=0.30, refresh=0.50)


def egm(o, mult_div, mult_svc, rates):
    s = 0.0
    for c in o["components"]:
        cat = c["category"]
        m = SERVICE_MARGIN[cat] * mult_svc[cat] if cat in SERVICE_MARGIN else MARGIN[CATEGORIES[cat][0]] * mult_div[CATEGORIES[cat][0]]
        k = RATE_KIND.get(o["kind"])
        s += c["ev"] * (rates[k] / BASE_RATE[k] if k else 1) * m
    return s


def field_set(md, ms, rates):
    v = np.array([egm(o, md, ms, rates) for o in elig])
    return set(np.argsort(-v)[:n_field])


one = lambda keys: {k: 1.0 for k in keys}
base = field_set(one(MARGIN), one(SERVICE_MARGIN), BASE_RATE)


def draw(margins=True, rates=True, sigma=0.4):
    md = {k: float(np.exp(rng.normal(0, sigma))) if margins else 1.0 for k in MARGIN}
    ms = {k: float(np.exp(rng.normal(0, sigma))) if margins else 1.0 for k in SERVICE_MARGIN}
    r = {k: float(v * np.exp(rng.uniform(np.log(0.5), np.log(2)))) if rates else v for k, v in BASE_RATE.items()}
    return len(field_set(md, ms, r) & base) / n_field


res = {}
for name, kw in (("margins", dict(rates=False)), ("rates", dict(margins=False)), ("all", {})):
    x = np.array([draw(**kw) for _ in range(500)])
    res[name] = dict(median_kept=round(float(np.median(x)), 3), p5_kept=round(float(np.percentile(x, 5)), 3))
flat = field_set({k: 1 / MARGIN[k] for k in MARGIN}, {k: 1 / SERVICE_MARGIN[k] for k in SERVICE_MARGIN}, BASE_RATE)
res["no_margins_rank_by_revenue"] = dict(kept=round(len(flat & base) / n_field, 3))

# implied blended gross margin on the test world's division mix vs CNL's reported gross margin
mix = json.load(open(f"{O}/app_stats.json"))["stats"]["division_mix"]
blended = sum(MARGIN[d] * s for d, s in mix.items()) / sum(mix.values())

pil = json.load(open(f"{O}/pilot.json"))
out = dict(field_slots=n_field, eligible=len(elig), field_list_kept=res,
           blended_gross_margin=round(blended, 4), cnl_reported_gross_margin_range=[0.0694, 0.0955],  # StockAnalysis, last six fiscal years
           pilot_cost_low=pil["pilot_cost_low_inr"], pilot_cost_high=pil["pilot_cost_inr"], ebitda_margin=pil["ebitda_margin"],
           breakeven_low=pil["breakeven_low_inr"], breakeven_high=pil["breakeven_incremental_revenue_inr"])
print(json.dumps(out, indent=1))
json.dump(out, open(f"{O}/sensitivity.json", "w"), indent=1)
