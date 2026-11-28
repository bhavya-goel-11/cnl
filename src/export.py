"""Bundle everything the prototype page and the deck need (v2). Numbers are computed, never typed.
Writes site/meta.json, site/accounts.json, site/opps.json and out/app_stats.json."""
import json, os
import numpy as np
import pandas as pd
from catalog import CATEGORIES, SOLUTIONS, DIVISIONS, build_sales_org, MARGIN, SERVICE_MARGIN

D, O, S = "/home/claude/cnl/data", "/home/claude/cnl/out", "/home/claude/cnl/site"
lines = pd.read_csv(f"{D}/u_lines.csv")
acc = pd.read_csv(f"{D}/u_accounts.csv").fillna({"verticals": ""})
led = pd.read_csv(f"{D}/u_ledger_resolved.csv")
sig = pd.read_csv(f"{D}/u_signals.csv").dropna(subset=["account_id"])
op = json.load(open(f"{O}/opportunities.json"))
bt = json.load(open(f"{O}/backtest.json"))
er = json.load(open(f"{D}/entity_resolution.json"))
pilot = json.load(open(f"{O}/pilot.json"))
scen = json.load(open(f"{D}/scenario.json"))
up = json.load(open(f"{O}/upsell.json"))

# what the simulation assumed, measured from ground truth
tl = pd.read_csv(f"{D}/truth_invoice_lines.csv"); tp = pd.read_csv(f"{D}/truth_projects.csv")
need = 0.0
for r in tp.itertuples():
    for c, m in json.loads(r.components):
        if m < 36:
            lo, hi = CATEGORIES[c][3]; need += (lo + hi) / 2 * r.scale * CATEGORIES[c][2]
got = tl[tl.source == "project"].value_inr.sum()
adiv = lines.groupby("account_id").division.nunique()
stats = dict(accounts=int(len(acc)), true_companies=2000, invoice_lines=int(len(lines)), months=36,
             revenue_cr=round(lines.value_inr.sum() / 1e7, 1), share_le2_divisions=round(float((adiv <= 2).mean()), 3),
             avg_divisions=round(float(adiv.mean()), 2), solution_capture_rate=round(got / need, 3),
             annuity_share=round(float(lines[lines.annuity].value_inr.sum() / lines.value_inr.sum()), 4),
             division_mix={d: round(float(v), 3) for d, v in (lines.groupby("division").value_inr.sum() / lines.value_inr.sum()).items()},
             signals=int(len(sig)), project_mix=tp.template.map(lambda t: "known" if t in SOLUTIONS else "ad-hoc" if t == "ADHOC" else "hidden").value_counts().to_dict())

robust = {}
for sc in ("aligned", "realistic", "harsh"):
    od = O if sc == "realistic" else f"/home/claude/cnl/out_{sc}"
    dd = D if sc == "realistic" else f"/home/claude/cnl/data_{sc}"
    try:
        b = json.load(open(f"{od}/backtest.json")); o = json.load(open(f"{od}/opportunities.json")); e = json.load(open(f"{dd}/entity_resolution.json"))
        eng = b["backtest"].get("Our engine", b["backtest"]["Engine, + learned templates"])
        robust[sc] = dict(auc=eng["auc"], hit3=eng["hit_rate@3"],
                          assoc_hit3=b["backtest"]["Association rules"]["hit_rate@3"], pop_hit3=b["backtest"]["Most popular product"]["hit_rate@3"],
                          sol_hit=o["test_report"][TR]["solution_hit_rate"] if (TR := ("+ learned templates" if b.get("chosen_variant", "learned") == "learned" else "CNL templates only")) else 0,
                          sol_random=o["test_report"][TR]["random_solution_hit_rate"],
                          er_precision=e["pair_precision"], er_recall=e["pair_recall"])
    except FileNotFoundError:
        pass

MONTHS = [f"{['Dec','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov'][m % 12]} {str(2023 + (m + 11) // 12)[2:]}" for m in range(40)]
ids = sorted({o["account_id"] for o in op["opps"]} | {d["account_id"] for d in op["demo_signals"]})
ai = acc.set_index("account_id")
accounts = []
for a in ids:
    g = lines[lines.account_id == a]
    g8 = g[g.month >= 12]
    q = g8.assign(q=(g8.month - 12) // 3).groupby(["q", "division"]).value_inr.sum()
    cats = g.groupby("category").agg(last=("month", "max"), value=("value_inr", "sum"))
    recs = led[led.account_id == a]
    s = sig[sig.account_id == a]
    r = ai.loc[a]
    accounts.append(dict(id=a, name=str(r["name"]), name_source=str(r.name_source), city=str(r.city), region=str(r.region),
                         type=str(r.type), crm_source=str(r.crm_source), verticals=[v for v in str(r.verticals).split("|") if v],
                         n_sites=int(r.n_sites), spend=int(g.value_inr.sum()),
                         quarters={d: [int(q.get((k, d), 0)) for k in range(8)] for d in DIVISIONS},
                         records=[dict(division=x.division, id=x.div_customer_id, name=x.customer_name, city=x.ncity,
                                       gstin=None if pd.isna(x.gstin) else x.gstin) for x in recs.itertuples()],
                         signals=[dict(when=MONTHS[int(x.month)], signal=x.signal,
                                       detail=SOLUTIONS[x.hint_solution][0] if isinstance(x.hint_solution, str) else
                                       ", ".join(CATEGORIES[c][1] for c in x.hint_categories.split("|")) if isinstance(x.hint_categories, str) else None)
                                  for x in s.sort_values("month").itertuples()]))

meta = dict(today="2026-11-28", stats=stats, er=er, backtest=bt["backtest"], walk_forward=bt["walk_forward"],
            calibration=bt["calibration"], importance=bt["importance"], template_recovery=bt["template_recovery"],
            test_report=op["test_report"], replay=op["replay"], thresholds=op["thresholds"], pilot=pilot, scenario=scen,
            chosen_variant=bt.get("chosen_variant", "learned"), upsell={k: up[k] for k in ("drift", "renewal", "wallet", "attach_overall", "refresh_note")},
            sizing=op["sizing"], demo=op["demo_signals"], assumptions=op["assumptions"],
            margins=dict(division=MARGIN, services=SERVICE_MARGIN),
            robustness=robust, overlaps=len(op["overlaps"]), digests=op["digests"],
            divisions=DIVISIONS, categories={k: dict(division=v[0], label=v[1]) for k, v in CATEGORIES.items()},
            reps=build_sales_org(), n_scored_now=int(len(pd.read_csv(f"{O}/scores_now.csv"))))


def dump_lines(arr, path):
    with open(path, "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(x, separators=(",", ":"), ensure_ascii=False, default=str) for x in arr) + "\n]\n")


os.makedirs(S, exist_ok=True)
dump_lines(op["opps"], f"{S}/opps.json")
dump_lines(accounts, f"{S}/accounts.json")
json.dump(meta, open(f"{S}/meta.json", "w"), separators=(",", ":"), ensure_ascii=False, default=str)
json.dump(dict(stats=stats, robustness=robust), open(f"{O}/app_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1)); print(json.dumps(robust, indent=1))
for f in os.listdir(S):
    print(f, os.path.getsize(f"{S}/{f}") // 1024, "KB")
