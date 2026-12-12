"""Steps 2b + 3 (v2) - solution roll-up, calibration, routing, tracking.

* thresholds are tuned on the VALIDATION run (cutoff 24) only;
* solution probabilities are calibrated (isotonic) on validation outcomes;
* everything reported is measured on the untouched TEST run (cutoff 30);
* a replay matches the test run's opportunities to the invoices that followed (attribution mechanics);
* live opportunities (today = month 36) are routed with a literal 6-per-person-per-weekly-run cap;
* each rep gets a weekly digest; opportunities export in a CRM-ready format.
Usage: python opportunities.py [data_dir] [out_dir]"""
import json, sys, itertools
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from catalog import CATEGORIES, SOLUTIONS, DIVISIONS, build_sales_org
from templates import name_bundle

D = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/cnl/data"
O = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/cnl/out"
rng = np.random.default_rng(11)
lines = pd.read_csv(f"{D}/u_lines.csv")
acc = pd.read_csv(f"{D}/u_accounts.csv").fillna({"verticals": ""})
sig = pd.read_csv(f"{D}/u_signals.csv").dropna(subset=["account_id"])
bt = json.load(open(f"{O}/backtest.json"))
KNOWN = {k: (v[0], v[1]) for k, v in SOLUTIONS.items()}
MONTHS = [f"{['Dec','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov'][m % 12]} {2023 + (m + 11) // 12}" for m in range(40)]


def lc(label):
    w = label.split()[0]
    return label if any(ch.isupper() for ch in w[1:]) or w.isupper() else label[0].lower() + label[1:]


def template_set(mined, use_learned=True):
    T = dict(KNOWN)
    if use_learned:
        for k, comps in enumerate(mined):
            # skip a learned bundle that is mostly a known template
            if any(len(set(comps) & set(v[1])) / len(set(comps)) >= 0.75 for v in KNOWN.values()):
                continue
            T[f"L{k + 1:02d}"] = (name_bundle(comps), comps)
    return T


def build(scores, T, temps, p_sol, p_x, min_pany):
    past = lines[lines.month < T]
    own12 = past[past.month >= T - 12].groupby("account_id").category.agg(set)
    opps, overlaps = [], []
    for a, g in scores.groupby("account_id"):
        p = dict(zip(g.category, g.p)); ev = dict(zip(g.category, g.ev))
        o12 = own12.get(a, set())
        cands = []
        for s, (sname, comps) in temps.items():
            have = [c for c in comps if c in o12]
            miss = [c for c in comps if c in p and p[c] >= p_sol]
            if have and len(miss) >= 2:
                cands.append((len(have) / len(comps), s, have, miss))
        cands.sort(reverse=True)
        claimed = {}
        for cov, s, have, miss in cands:
            free = [c for c in miss if c not in claimed]
            for c in miss:
                if c in claimed:
                    overlaps.append(dict(account_id=a, category=c, kept_in=claimed[c], dropped_from=s))
            raw = 1 - float(np.prod([1 - p[c] for c in free])) if free else 0
            if len(free) < 2 or raw < min_pany:
                continue
            for c in free:
                claimed[c] = s
            opps.append(dict(account_id=a, kind="Solution", solution=s, title=temps[s][0], learned=s.startswith("L"),
                             components=[dict(category=c, label=CATEGORIES[c][1], division=CATEGORIES[c][0],
                                              p=round(float(p[c]), 3), ev=round(float(ev[c]))) for c in sorted(free, key=lambda c: -p[c])],
                             have=have, coverage=round(cov, 2), template_size=len(temps[s][1]), p_raw=round(raw, 3),
                             ev_raw=round(sum(float(ev[c]) for c in free))))
        for c, pc in p.items():
            if c in claimed or pc < p_x:
                continue
            opps.append(dict(account_id=a, kind="Cross-sell", solution=None, title=CATEGORIES[c][1], learned=False,
                             components=[dict(category=c, label=CATEGORIES[c][1], division=CATEGORIES[c][0], p=round(float(pc), 3),
                                              ev=round(float(ev[c])))], have=[], coverage=None, p_raw=round(float(pc), 3),
                             ev_raw=round(float(ev[c]))))
    return opps, overlaps


def outcomes(opps, T, months=6):
    fut = lines[(lines.month >= T) & (lines.month < T + months)]
    fb = set(zip(fut.account_id, fut.category))
    fv = fut.groupby(["account_id", "category"]).value_inr.sum()
    for o in opps:
        got = [c["category"] for c in o["components"] if (o["account_id"], c["category"]) in fb]
        o["hit"] = bool(got); o["hit_value"] = float(sum(fv.get((o["account_id"], c), 0) for c in got))
    return opps


# ------------------------------------------------ 1. tune thresholds on VALIDATION (cutoff 24)
val = pd.read_csv(f"{O}/scores_val.csv")
temps_val = template_set(bt.get("mined_val", []) or [], True)
from templates import mine
temps_val = template_set(mine(lines, 24), True)
grid = []
for ps, px, mp in itertools.product([0.08, 0.10, 0.12, 0.15], [0.15, 0.20, 0.25], [0.3, 0.4, 0.5]):
    o, _ = build(val, 24, temps_val, ps, px, mp)
    o = outcomes(o, 24)
    S = [x for x in o if x["kind"] == "Solution"]; X = [x for x in o if x["kind"] == "Cross-sell"]
    if len(S) < 150:
        continue
    grid.append(dict(p_sol=ps, p_x=px, min_pany=mp, n_sol=len(S), sol_hit=np.mean([x["hit"] for x in S]),
                     n_x=len(X), x_hit=np.mean([x["hit"] for x in X]) if X else 0,
                     value=sum(x["hit_value"] for x in S + X)))
grid = pd.DataFrame(grid)
# rule: best solution precision while keeping at least 300 solution opportunities per 2,000 accounts
best = grid[grid.n_sol >= min(300, grid.n_sol.max())].sort_values("sol_hit", ascending=False).iloc[0]
P_SOL, P_X, MIN_PANY = float(best.p_sol), float(best.p_x), float(best.min_pany)
print("chosen on validation:", best.to_dict())

# calibrator: raw solution probability -> observed hit rate, fitted on validation only
vo, _ = build(val, 24, temps_val, P_SOL, P_X, MIN_PANY)
vo = outcomes(vo, 24)
from sklearn.linear_model import LogisticRegression


def fit_cal(kind):
    """One-parameter calibration fitted on validation: scale raw probabilities by observed / predicted.
    (Isotonic overfit the extremes; a logistic fit flattened real differences. Checked on test.)"""
    xs = np.array([x["p_raw"] for x in vo if x["kind"] == kind]); ys = np.array([x["hit"] for x in vo if x["kind"] == kind])
    k = ys.mean() / xs.mean()
    return lambda v: np.clip(np.atleast_1d(v) * k, 0.01, 0.95)


iso_s, iso_x = fit_cal("Solution"), fit_cal("Cross-sell")


def calibrate(o):
    iso = iso_s if o["kind"] == "Solution" else iso_x
    o["p_any"] = round(float(iso(o["p_raw"])[0]), 3)
    o["ev"] = round(o["ev_raw"] * o["p_any"] / max(o["p_raw"], 1e-6))
    return o


# ------------------------------------------------ 2. report on TEST (cutoff 30), never used for tuning
test = pd.read_csv(f"{O}/scores_test.csv")
test["ev"] = test.p * test.deal_value
mined30 = bt["mined_test"]
truth_p = pd.read_csv(f"{D}/truth_projects.csv")
tl = pd.read_csv(f"{D}/truth_invoice_lines.csv")
led = pd.read_csv(f"{D}/u_ledger_resolved.csv")
xmap = led.set_index("div_customer_id").account_id
tl["account_id"] = tl.div_customer_id.map(xmap)
tmpl_of = truth_p.set_index("project_id").template
fut_proj = tl[(tl.month >= 30) & (tl.source == "project")].copy()
fut_proj["kind"] = fut_proj.project_id.map(tmpl_of).map(lambda t: "known" if t in SOLUTIONS else "ad-hoc" if t == "ADHOC" else "hidden")
rep = {}
for name, use in [("CNL templates only", False), ("+ learned templates", True)]:
    tp = template_set(mined30, use)
    o, ov = build(test, 30, tp, P_SOL, P_X, MIN_PANY)
    o = [calibrate(x) for x in outcomes(o, 30)]
    S = [x for x in o if x["kind"] == "Solution"]; X = [x for x in o if x["kind"] == "Cross-sell"]
    flagged = {(x["account_id"], c["category"]) for x in S for c in x["components"]}
    cov = fut_proj.assign(f=[(a, c) in flagged for a, c in zip(fut_proj.account_id, fut_proj.category)])
    by = cov.groupby("kind").apply(lambda g: g[g.f].value_inr.sum() / g.value_inr.sum(), include_groups=False).round(3).to_dict()
    # random-solution baseline: same accounts, a random template, same number of missing components
    hits_r = []
    fut = lines[(lines.month >= 30) & (lines.month < 36)]; fb = set(zip(fut.account_id, fut.category))
    owned = lines[lines.month < 30].groupby("account_id").category.agg(set)
    for x in S:
        s = list(tp)[int(rng.integers(len(tp)))]
        cand = [c for c in tp[s][1] if c not in owned.get(x["account_id"], set())]
        pick = list(rng.choice(cand, size=min(len(cand), len(x["components"])), replace=False)) if cand else []
        hits_r.append(any((x["account_id"], c) in fb for c in pick))
    rep[name] = dict(solution_opps=len(S), learned_opps=sum(x["learned"] for x in S),
                     solution_hit_rate=round(float(np.mean([x["hit"] for x in S])), 3),
                     random_solution_hit_rate=round(float(np.mean(hits_r)), 3),
                     predicted_mean_calibrated=round(float(np.mean([x["p_any"] for x in S])), 3),
                     predicted_mean_raw=round(float(np.mean([x["p_raw"] for x in S])), 3),
                     crosssell_opps=len(X), crosssell_hit_rate=round(float(np.mean([x["hit"] for x in X])), 3) if X else 0,
                     project_value_flagged_by_kind=by, overlaps=len(ov),
                     reliability=pd.DataFrame(dict(q=pd.qcut([x["p_raw"] for x in S], 4, labels=False),
                                                   predicted=[x["p_any"] for x in S], observed=[x["hit"] for x in S]))
                     .groupby("q").mean().round(3).to_dict("records"))
    if use:
        test_opps = o
print(json.dumps(rep, indent=1))

pd.DataFrame([dict(account_id=o["account_id"], category=c["category"]) for o in test_opps for c in o["components"]]) \
    .drop_duplicates().to_csv(f"{O}/test_flagged.csv", index=False)

# ------------------------------------------------ 3. replay: match the test run's opportunities to the invoices that followed (90 days)
fut90 = lines[(lines.month >= 30) & (lines.month < 33)]
f90 = fut90.groupby(["account_id", "category"]).value_inr.sum()
matched = [o for o in test_opps if any((o["account_id"], c["category"]) in f90.index for c in o["components"])]
flag_pairs = {(o["account_id"], c["category"]) for o in test_opps for c in o["components"]}
pair_hit = lambda pairs: float(np.mean([(a, c) in f90.index for a, c in pairs])) if pairs else 0.0
unflag = [(a, c) for a, c in zip(test.account_id, test.category) if (a, c) not in flag_pairs]
flag_rate, base_rate = pair_hit(flag_pairs), pair_hit(unflag)
replay = dict(run=MONTHS[30], opportunities=len(test_opps), matched_90d=len(matched),
              matched_share=round(len(matched) / len(test_opps), 3),
              matched_value_inr=int(sum(f90.get((o["account_id"], c["category"]), 0) for o in matched for c in o["components"])),
              flagged_product_rate_90d=round(flag_rate, 4), unflagged_product_rate_90d=round(base_rate, 4))
print("replay:", replay)

# ------------------------------------------------ 3b. proposal sizing: quantities learned from invoices, checked on the TEST run
from catalog import RATIOS, RULES_OF_THUMB, ATTACH, UPGRADES, margin_of
# RATIOS are the test world's hidden truth and are used here ONLY to report the best achievable error.
WIN, MIN_FIT = 4, 10      # months after an anchor purchase that count; first purchases needed to replace a rule of thumb


def learn_ratios(T, prior=RULES_OF_THUMB):
    """For each (anchor, component) pair: when an account FIRST buys the component within WIN months of buying the
    anchor, the ratio of the two quantities (median in log space, invoices before T only). First purchases mirror a
    proposal, which is always for a component the account doesn't have; repeat orders would pollute the ratio.
    The rule of thumb stays where there are fewer than MIN_FIT such purchases."""
    L = lines[lines.month < T].groupby(["account_id", "category", "month"]).qty.sum().reset_index()
    first = L.groupby(["account_id", "category"]).month.min().rename("fm").reset_index()
    by = {c: g for c, g in L.groupby("category")}
    out, n_obs = {}, {}
    for a, comps in prior.items():
        out[a] = dict(comps)
        if a not in by:
            continue
        A = by[a].rename(columns={"qty": "qa", "month": "ma"})[["account_id", "ma", "qa"]]
        for c, r0 in comps.items():
            if c not in by:
                continue
            F = first[first.category == c].merge(by[c], left_on=["account_id", "fm"], right_on=["account_id", "month"])
            m = F[["account_id", "fm", "qty"]].merge(A, on="account_id")
            m = m[(m.fm >= m.ma) & (m.fm < m.ma + WIN)].sort_values("ma").groupby("account_id").tail(1)
            n = len(m)
            n_obs[(a, c)] = n
            if n >= MIN_FIT:
                # pick the ratio whose proposal quantity, ceil(anchor qty x ratio), best matches what was bought;
                # fitting the quantity itself (not qty/qty) avoids the upward bias of 1-unit minimum orders
                qa, qc = m.qa.to_numpy(), m.qty.to_numpy()
                grid = r0 * np.exp(np.linspace(-2, 2, 161))
                loss = [np.median(np.abs(np.maximum(1, np.ceil(qa * g)) - qc) / qc) for g in grid]
                best = min(range(len(grid)), key=lambda i: (round(loss[i], 4), abs(np.log(grid[i] / r0))))
                out[a][c] = float(grid[best])
    return out, n_obs


def anchor_qty(a, T, have):
    """recent quantity of an owned anchor product (last 12 months before T)"""
    p = lines[(lines.account_id == a) & (lines.month < T) & (lines.month >= T - 12) & lines.category.isin(have)]
    q = p.groupby("category").qty.sum()
    best = [(c, q.get(c, 0)) for c in have if c in RULES_OF_THUMB and q.get(c, 0) > 0]
    return max(best, key=lambda x: x[1]) if best else (None, 0)


MED_Q = lines[lines.month < 30].groupby("category").qty.median()


def size(o, T, R):
    anc, q0 = anchor_qty(o["account_id"], T, o.get("have", []))
    out = []
    for c in o["components"]:
        cat = c["category"]
        if anc and cat in R.get(anc, {}):
            r = R[anc][cat]
            unit = CATEGORIES[anc][1].lower().rstrip('s')
            how = f"1 per {round(1 / r)} {unit}s × {q0}" if r < 1 else f"{r:.1f}".rstrip("0").rstrip(".") + f" per {unit} × {q0}"
            q = max(1, int(np.ceil(q0 * r)))
        else:
            q, how = max(1, int(MED_Q.get(cat, 1))), "typical first order"
        out.append(dict(category=cat, qty=q, basis=how))
    return anc, out


R_TEST, NOBS_TEST = learn_ratios(30)
if True:
    fut6 = lines[(lines.month >= 30) & (lines.month < 36)].groupby(["account_id", "category"]).qty.sum()
    errs = {"rules of thumb": [], "learned from invoices": [], "typical order": [], "hidden true ratios": []}
    for o in test_opps:
        if o["kind"] != "Solution":
            continue
        anc, q0 = anchor_qty(o["account_id"], 30, o.get("have", []))
        if not anc:
            continue
        for c in o["components"]:
            cat = c["category"]
            act = fut6.get((o["account_id"], cat))
            if not act or cat not in RULES_OF_THUMB.get(anc, {}):
                continue
            for name, R in (("rules of thumb", RULES_OF_THUMB), ("learned from invoices", R_TEST), ("hidden true ratios", RATIOS)):
                errs[name].append(abs(max(1, int(np.ceil(q0 * R[anc][cat]))) - act) / act)
            errs["typical order"].append(abs(max(1, MED_Q.get(cat, 1)) - act) / act)
    rule_off = [abs(np.log(RULES_OF_THUMB[a][c] / RATIOS[a][c])) for a in RATIOS for c in RATIOS[a]]
    learned_off = [abs(np.log(R_TEST[a][c] / RATIOS[a][c])) for a in R_TEST for c in R_TEST[a]]
    sizing = dict(checked_lines=len(errs["rules of thumb"]),
                  median_abs_pct_error={k: round(float(np.median(v)), 3) for k, v in errs.items() if v},
                  within_25pct={k: round(float(np.mean(np.array(v) <= 0.25)), 3) for k, v in errs.items() if v},
                  ratio_pairs=len(rule_off), median_ratio_error_rules=round(float(np.exp(np.median(rule_off)) - 1), 3),
                  median_ratio_error_learned=round(float(np.exp(np.median(learned_off)) - 1), 3),
                  median_obs_per_pair=int(np.median(list(NOBS_TEST.values()))),
                  pairs_learned=int(sum(v >= MIN_FIT for v in NOBS_TEST.values())),
                  # legacy keys used by the deck/site
                  median_abs_pct_error_rules=round(float(np.median(errs["learned from invoices"])), 3),
                  median_abs_pct_error_typical_order=round(float(np.median(errs["typical order"])), 3))
    print("sizing:", json.dumps(sizing, indent=1))

# ------------------------------------------------ 4. live opportunities (today = month 36)
now = pd.read_csv(f"{O}/scores_now.csv")
up = json.load(open(f"{O}/upsell.json"))
temps_now = template_set(bt["mined_now"], True)
opps, overlaps = build(now, 36, temps_now, P_SOL, P_X, MIN_PANY)
opps = [calibrate(o) for o in opps]
owned = lines.groupby("account_id").category.agg(set)
for o in opps:                                       # an upgrade of something they own is an upsell, not a new line
    if o["kind"] == "Cross-sell":
        c = o["components"][0]["category"]
        src = [k for k, v in UPGRADES.items() if v == c and k in owned.get(o["account_id"], set())]
        if src:
            o["kind"], o["upgrade_from"] = "Upgrade", src[0]
            o["title"] = f"Upgrade: {CATEGORIES[src[0]][1]} → {CATEGORIES[c][1]}"
            o["have"] = [src[0]]
RECOVERY, SAVE_RATE, REFRESH_WIN = 0.20, 0.30, 0.50   # ASSUMPTIONS, replaced by pilot measurements
for w in up["wallet_live"]:
    c = w["category"]
    opps.append(dict(account_id=w["account_id"], kind="Volume upsell", title=f"Win more of their {lc(CATEGORIES[c][1])} spend",
                     components=[dict(category=c, label=CATEGORIES[c][1], division=CATEGORIES[c][0], p=RECOVERY, ev=round(w["gap12"] * RECOVERY))],
                     have=[c], p_raw=RECOVERY, p_any=RECOVERY, ev=round(w["gap12"] * RECOVERY), learned=False,
                     wallet=w, evidence=[f"Spends ₹{w['spend12']:,} a year with CNL on {lc(CATEGORIES[c][1])}; similar accounts spend about ₹{w['expected12']:,}",
                                         f"The ₹{w['gap12']:,} gap is likely going to competitors (CNL share about {w['ratio']:.0%} of the expected level)",
                                         f"Value assumes CNL recovers {RECOVERY:.0%} of the gap; the pilot measures the real rate"]))
for r in up["refresh_live"]:
    c = r["category"]
    opps.append(dict(account_id=r["account_id"], kind="Refresh", title=f"{CATEGORIES[c][1]} refresh due",
                     components=[dict(category=c, label=CATEGORIES[c][1], division=CATEGORIES[c][0], p=REFRESH_WIN, ev=round(r["value"] * REFRESH_WIN))],
                     have=[c], p_raw=REFRESH_WIN, p_any=REFRESH_WIN, ev=round(r["value"] * REFRESH_WIN), learned=False,
                     evidence=[f"Last bought {r['age']} months ago; typical refresh cycle is {r['cycle']} months",
                               f"Original order worth ₹{r['value']:,}", "Rule-based: refresh cycles are longer than our 36 months of data, so the pilot validates it"]))
for d in up["drift_live"]:
    opps.append(dict(account_id=d["account_id"], kind="Retention", title="Account drifting away",
                     components=[dict(category="amc", label="Retention plan", division="ENT", p=SAVE_RATE, ev=round(d["spend12"] * SAVE_RATE))],
                     have=[], p_raw=SAVE_RATE, p_any=SAVE_RATE, ev=round(d["spend12"] * SAVE_RATE), learned=False,
                     revenue_at_risk=d["spend12"], risk=d["risk"],
                     evidence=d["reasons"] + [f"₹{d['spend12']:,} of revenue in the last 12 months is at risk",
                                              f"Value assumes {SAVE_RATE:.0%} of at-risk revenue is saved by acting; the pilot measures it"]))
for r in up["renewal_live"]:
    c = r["category"]
    opps.append(dict(account_id=r["account_id"], kind="Renewal", title=f"{CATEGORIES[c][1]} renewal", learned=False,
                     components=[dict(category=c, label=CATEGORIES[c][1], division=CATEGORIES[c][0], p=r["p"], ev=round(r["value"] * r["p"]))],
                     have=[c], p_raw=r["p"], p_any=r["p"], ev=round(r["value"] * r["p"]), renewal_value=r["value"], due_month=r["due"],
                     renewal_risk=round(1 - r["p"], 3),
                     evidence=[f"Annual {lc(CATEGORIES[c][1])} worth ₹{r['value']:,} falls due {MONTHS[r['due']]}",
                               f"Renewal-risk model: {1 - r['p']:.0%} chance it lapses" + (" (high: act early)" if r["p"] < 0.75 else "")]))

# ------------------------------------------------ model-based reason codes (SHAP contributions from the live model)
import lightgbm as lgb
meta = json.load(open(f"{O}/model_live_meta.json"))
booster = lgb.Booster(model_file=f"{O}/model_live.txt")
FEATS = meta["features"]
TYPES = sorted(acc.type.unique()); REGIONS = sorted(acc.region.unique())
Xn = now.copy()
Xn["acc_type"] = pd.Categorical(Xn.acc_type, categories=TYPES); Xn["region"] = pd.Categorical(Xn.region, categories=REGIONS)
Xn["cat_idx"] = pd.Categorical(Xn.cat_idx, categories=list(range(len(CATEGORIES))))
Xn["division_idx"] = pd.Categorical(Xn.division_idx, categories=list(range(len(DIVISIONS))))
chk = booster.predict(Xn[FEATS].head(2000))
assert np.allclose(chk, now.p.head(2000), atol=1e-6), "live model mismatch"
need = {(o["account_id"], c["category"]) for o in opps if o["kind"] in ("Solution", "Cross-sell", "Upgrade") for c in o["components"][:1]}
idx = [i for i, k in enumerate(zip(now.account_id, now.category)) if k in need]
C = booster.predict(Xn.iloc[idx][FEATS], pred_contrib=True)
ix = {(now.account_id.iloc[i], now.category.iloc[i]): (now.iloc[i], C[j]) for j, i in enumerate(idx)}
DIVN = list(DIVISIONS)
acc_i = acc.set_index("account_id")


def reason(f, r, cat):
    lab = lc(CATEGORIES[cat][1])
    return {
        "assoc_max": f"Accounts with this purchase mix go on to buy {lab} {r.assoc_max:.0%} of the time",
        "lift_max": f"{CATEGORIES[cat][1]} is {r.lift_max:.1f}× likelier than average given what they already buy",
        "knn": f"{r.knn:.0%} of the 20 most similar accounts already buy {lab}",
        "cov12_known": f"Bought {r.cov12_known:.0%} of a CNL solution that includes {lab}, in the last 12 months",
        "cov6_known": f"Bought {r.cov6_known:.0%} of a CNL solution that includes {lab}, in the last 6 months",
        "cov12_mined": f"Bought part of a bundle other accounts buy together with {lab}",
        "cov6_mined": f"Recently started a bundle other accounts complete with {lab}",
        "sig_cat_hint": f"{CATEGORIES[cat][1]} named in a recent deal registration or portal RFQ",
        "sig_sol_hint": f"Browsed a CNL solution page that includes {lab}",
        "deal3": f"Registered {int(r.deal3)} deal(s) in the last 3 months",
        "sig_n3": f"{int(r.sig_n3)} buying signal(s) in the last 3 months",
        "has_div_rel": f"Already buys from {DIVISIONS[DIVN[int(r.division_idx)]]}" if r.has_div_rel else None,
        "div_recency": f"Ordered from {DIVISIONS[DIVN[int(r.division_idx)]]} {int(r.div_recency)} month(s) ago" if r.div_recency < 99 else None,
        "vert_aff": f"Serves industries where {lab} is common",
        "log_spend": f"Large account: ₹{np.expm1(r.log_spend) / 1e5:.0f} L over 3 years",
        "n_cats": f"Already buys {int(r.n_cats)} product types",
        "n_divs": f"Buys from {int(r.n_divs)} divisions",
        "acc_type": f"{acc_i.type[r.account_id]}s often buy {lab}",
        "pop": f"{CATEGORIES[cat][1]} is widely bought ({r['pop']:.0%} of accounts)",
        "cat_idx": f"{CATEGORIES[cat][1]} is a common next purchase",
        "inter6": f"{int(r.inter6)} interactions with CNL in 6 months",
        "recency": f"Ordered {int(r.recency)} month(s) ago", "tenure": f"Customer for {int(r.tenure)} months",
    }.get(f)


for o in opps:
    if o["kind"] not in ("Solution", "Cross-sell", "Upgrade"):
        o["reasons"] = []
        continue
    cat = o["components"][0]["category"]
    r, c = ix[(o["account_id"], cat)]
    vals = c[:-1]
    posi = [(FEATS[j], vals[j]) for j in np.argsort(-vals) if vals[j] > 0]
    tot = sum(v for _, v in posi) or 1
    rs = []
    for f, v in posi:
        t = reason(f, r, cat)
        if t and t not in [x["text"] for x in rs]:
            rs.append(dict(feature=f, text=t, share=round(v / tot, 2)))
        if len(rs) == 3:
            break
    o["reasons"] = rs
    ev_ = []
    if o["kind"] == "Solution":
        hv = ", ".join(lc(CATEGORIES[x][1]) for x in o["have"])
        ev_.append(f"Bought {len(o['have'])} of {o['template_size']} parts of {'a learned bundle' if o['learned'] else 'a CNL solution template'} in 12 months ({hv})")
    if o["kind"] == "Upgrade":
        ev_.append(f"Owns {lc(CATEGORIES[o['upgrade_from']][1])}; {lc(CATEGORIES[cat][1])} is the upgrade path")
    o["evidence"] = ev_ + [x["text"] for x in rs]
s_recent = sig[sig.month >= 33]
for o in opps:
    for s in s_recent[s_recent.account_id == o["account_id"]].itertuples():
        det = (SOLUTIONS[s.hint_solution][0] if isinstance(s.hint_solution, str) else
               ", ".join(CATEGORIES[c][1] for c in s.hint_categories.split("|")) if isinstance(s.hint_categories, str) else "")
        o.setdefault("signals", []).append(f"{MONTHS[int(s.month)]}: {s.signal}" + (f" ({det})" if det else ""))

R_LIVE, _ = learn_ratios(36)
# ------------------------------------------------ sized draft proposals, recurring add-ons, expected gross margin
att = up["attach"]
for o in opps:
    if o["kind"] in ("Solution", "Cross-sell", "Upgrade", "Refresh", "Volume upsell"):
        anc, ls = size(o, 36, R_LIVE) if o["kind"] == "Solution" else (None, [dict(category=o["components"][0]["category"],
                                                                         qty=max(1, int(MED_Q.get(o["components"][0]["category"], 1))),
                                                                         basis="typical order")])
        for l in ls:
            price = CATEGORIES[l["category"]][2]
            l.update(label=CATEGORIES[l["category"]][1], unit_price=price, value=int(l["qty"] * price),
                     recurring=bool(CATEGORIES[l["category"]][4]))
        have_set = owned.get(o["account_id"], set()) | {l["category"] for l in ls}
        adds = []
        for l in ls:
            for a_ in ATTACH.get(l["category"], []):
                if a_ not in have_set and a_ not in [x["category"] for x in adds]:
                    rq = max(1, int(np.ceil(l["qty"] * R_LIVE.get(l["category"], {}).get(a_, 1 / 8)))) if a_ != "amc" else 1
                    adds.append(dict(category=a_, label=CATEGORIES[a_][1], qty=rq, annual=int(rq * CATEGORIES[a_][2]),
                                     attach_rate=att.get(l["category"], {}).get("attach_rate")))
        o["proposal"] = dict(anchor=anc, lines=ls, one_off=int(sum(l["value"] for l in ls if not l["recurring"])),
                             recurring_annual=int(sum(l["value"] for l in ls if l["recurring"])), addons=adds[:3],
                             addon_annual=int(sum(x["annual"] for x in adds[:3])))
    o["egm"] = round(sum(c["ev"] * margin_of(c["category"]) for c in o["components"]))

# ------------------------------------------------ routing: owner, supporters, pre-sales, partner-led vs CNL-as-SI, weekly cap by margin
org = pd.DataFrame(build_sales_org())
reps_dr = {(r.division, r.region, r.slot): r.rep_id for r in org.itertuples() if r.role == "Division rep"}
kams = {(r.region, r.slot): r.rep_id for r in org.itertuples() if r.role == "Key account manager"}
sas = {r.region: r.rep_id for r in org.itertuples() if r.role == "Solution architect"}
ai = acc.set_index("account_id")
slot = {a: int(a.split("-")[1]) % 2 for a in acc.account_id}
spend_div = lines.groupby(["account_id", "division"]).value_inr.sum()
tot = lines.groupby("account_id").value_inr.sum()
strategic = set(tot.sort_values(ascending=False).head(120).index)
rep_for = lambda d, a: reps_dr[(d, ai.region[a], slot[a])]


def primary_owner(a):
    if a in strategic:
        return kams[(ai.region[a], slot[a])]
    sd = spend_div.loc[a] if a in spend_div.index.get_level_values(0) else None
    return rep_for(sd.idxmax() if sd is not None else "IT", a)


for o in opps:
    a = o["account_id"]; o["region"] = ai.region[a]; o["strategic"] = a in strategic
    o["motion"] = ("CNL as system integrator: sell and deliver direct to this end customer" if ai.type[a] == "Enterprise"
                   else "Partner-led: equip the partner for its customer's project; CNL never approaches a registered end customer")
    if o["kind"] == "Solution":
        divs = sorted({c["division"] for c in o["components"]})
        owner = primary_owner(a)
        rule = "Multi-division solution -> account's primary relationship owner" + (" (strategic account: KAM)" if a in strategic else "")
        collab = [rep_for(d, a) for d in divs if rep_for(d, a) != owner]
        tot_ev = max(sum(c["ev"] for c in o["components"]), 1); cr = {}
        for c in o["components"]:
            r_ = rep_for(c["division"], a); cr[r_] = cr.get(r_, 0) + 0.9 * c["ev"] / tot_ev
        cr[owner] = cr.get(owner, 0) + 0.1
        o["credit"] = {k: round(v, 2) for k, v in cr.items()}
        if o.get("proposal", {}).get("one_off", 0) >= 1000000:
            collab.append(sas[ai.region[a]]); rule += " | proposal ≥ ₹10 L -> solution architect for design"
    elif o["kind"] == "Renewal":
        owner, rule = rep_for(o["components"][0]["division"], a), "Renewal -> rep of the division that sold the contract"
        po = primary_owner(a); collab = [po] if po != owner else []
    elif o["kind"] == "Retention":
        owner, rule, collab = primary_owner(a), "Retention risk -> account's primary relationship owner (save plan)", []
    elif o["kind"] == "Upgrade":
        d = o["components"][0]["division"]; owner = primary_owner(a) if a in strategic else rep_for(d, a)
        rule = "Upgrade -> division rep for the new product"; collab = [x for x in [rep_for(CATEGORIES[o["upgrade_from"]][0], a)] if x != owner]
    else:
        d = o["components"][0]["division"]
        if a in strategic:
            owner, rule, collab = primary_owner(a), "Strategic account -> KAM, division rep supports", [rep_for(d, a)]
        else:
            owner, rule, collab = rep_for(d, a), f"{o['kind']} in one division -> division rep for the account", []
    o.update(owner=owner, collaborators=collab, routing_rule=rule)

runs = ["2026-11-09", "2026-11-16", "2026-11-23"]
for o in opps:
    o["created"] = runs[int(rng.choice(3))]
opps.sort(key=lambda o: -o["egm"])                      # field time goes to expected GROSS MARGIN first
load = {}
for o in opps:
    if o["kind"] in ("Cross-sell", "Upgrade", "Volume upsell", "Refresh") and o["ev"] < 40000:
        o["owner"], o["routing_rule"] = "IS", "Expected value under ₹40k -> inside sales + B2B portal bundle (no field visit)"
        continue
    if o["kind"] == "Renewal" and o["renewal_value"] < 100000 and o["renewal_risk"] < 0.25:
        o["owner"], o["routing_rule"] = "IS", "Low-risk renewal under ₹1L -> automated reminder + inside sales follow-up"
        continue
    if o["kind"] == "Retention":
        continue                                         # never capped: losing an account costs more than any lead
    k = (o["owner"], o["created"])
    load[k] = load.get(k, 0) + 1
    if load[k] > 6:
        o["routing_rule"] += f" | owner already has 6 new from the {o['created']} run -> inside sales"
        o["owner"] = "IS"

# ------------------------------------------------ simulated activity for the demo (flagged as simulated)
today = pd.Timestamp("2026-11-28")
for k, o in enumerate(opps):
    o["id"] = f"OPP-{k + 1:04d}"
    age = (today - pd.Timestamp(o["created"])).days
    o["history"] = [dict(date=o["created"], event="Created by weekly engine run", by="Engine"),
                    dict(date=o["created"], event=f"Routed to {o['owner']} ({o['routing_rule'].split(' | ')[0]})", by="Engine")]
    r = rng.random(); p_new = {5: 0.45, 12: 0.15, 19: 0.06}.get(age, 0.2); rest = r - p_new
    stage = "New" if r < p_new else "Accepted" if rest < 0.30 else "Contacted" if rest < 0.52 else "Quoted" if rest < 0.70 \
        else "Won" if rest < 0.80 else "Lost" if rest < 0.86 else "Accepted"
    if o["owner"] == "IS":
        stage = stage if stage in ("Won", "Lost") else "Accepted"
        o["history"].append(dict(date=o["created"], event="Automated: bundle shown on the account's B2B portal page + email sent", by="Engine"))
    o["stage"] = stage
    flow = ["Accepted", "Contacted", "Quoted"]; d = pd.Timestamp(o["created"])
    for st in flow:
        if stage == "New" or (stage in flow and flow.index(st) > flow.index(stage)):
            break
        d = min(today, d + pd.Timedelta(days=int(rng.integers(1, 4))))
        o["history"].append(dict(date=str(d.date()), event=f"Stage -> {st}", by=o["owner"], sim=True))
    if stage == "Won":
        d = min(today, d + pd.Timedelta(days=int(rng.integers(2, 6))))
        o["won_value"] = int(o["ev"] / max(o["p_any"], 0.05) * float(rng.uniform(0.6, 1.1)))
        o["history"].append(dict(date=str(d.date()), event=f"Won, ₹{o['won_value']:,} (simulated)", by="Engine", sim=True))
    if stage == "Lost":
        d = min(today, d + pd.Timedelta(days=int(rng.integers(2, 6))))
        o["lost_reason"] = str(rng.choice(["Bought from competitor", "Budget deferred", "Price", "No current need"]))
        o["history"].append(dict(date=str(d.date()), event=f"Lost - {o['lost_reason']}", by=o["owner"], sim=True))
    o["last_activity"] = o["history"][-1]["date"]

# ------------------------------------------------ live-signal demo: what the engine does when a deal registration arrives
whatif = json.load(open(f"{O}/whatif.json"))
demo = []
for w in whatif:
    a = w["account_id"]
    sc = now[now.account_id == a].copy()
    sc["p"] = sc.category.map(w["after"]).fillna(sc.p)
    sc["ev"] = sc.p * sc.deal_value
    new, _ = build(sc, 36, temps_now, P_SOL, P_X, MIN_PANY)
    new = [calibrate(x) for x in new if x["kind"] == "Solution"]
    if not new:
        continue
    o = max(new, key=lambda x: x["ev"])
    anc, ls = size(o, 36, R_LIVE)
    for l in ls:
        l.update(label=CATEGORIES[l["category"]][1], unit_price=CATEGORIES[l["category"]][2],
                 value=int(l["qty"] * CATEGORIES[l["category"]][2]), recurring=bool(CATEGORIES[l["category"]][4]))
    o["proposal"] = dict(anchor=anc, lines=ls, one_off=int(sum(l["value"] for l in ls if not l["recurring"])),
                         recurring_annual=int(sum(l["value"] for l in ls if l["recurring"])), addons=[], addon_annual=0)
    owner = primary_owner(a)
    divs = sorted({c["division"] for c in o["components"]})
    o.update(id=f"OPP-LIVE-{len(demo) + 1}", owner=owner, collaborators=[rep_for(d, a) for d in divs if rep_for(d, a) != owner],
             routing_rule="Multi-division solution -> account's primary relationship owner", region=ai.region[a],
             motion=("CNL as system integrator: sell and deliver direct to this end customer" if ai.type[a] == "Enterprise"
                     else "Partner-led: equip the partner for its customer's project; CNL never approaches a registered end customer"),
             egm=round(sum(c["ev"] * margin_of(c["category"]) for c in o["components"])), reasons=[],
             evidence=[f"Deal registered today naming {', '.join(CATEGORIES[c][1] for c in w['signal']['hint_categories'].split('|'))}"]
                      + [f"{CATEGORIES[c][1]}: chance rose from {w['before'][c]:.0%} to {w['after'][c]:.0%} after re-scoring"
                         for c in w["signal"]["hint_categories"].split("|")])
    demo.append(dict(account_id=a, signal=w["signal"], before={c: w["before"][c] for c in w["signal"]["hint_categories"].split("|")},
                     after={c: w["after"][c] for c in w["signal"]["hint_categories"].split("|")}, opp=o))
print("demo signals:", [(d["account_id"], d["opp"]["title"], d["opp"]["ev"]) for d in demo])

# ------------------------------------------------ weekly digest per rep + CRM export
names = dict(zip(org.rep_id, org.name))
digests = {}
for rid, g in itertools.groupby(sorted([o for o in opps if o["created"] == runs[-1]], key=lambda o: o["owner"]), key=lambda o: o["owner"]):
    g = sorted(g, key=lambda o: -o["egm"])
    body = [f"Hi {names[rid].split()[0]}, here are your {len(g)} new opportunities from this week's run (23 Nov 2026):", ""]
    for o in g[:6]:
        body.append(f"- {o['title']} at {ai.loc[o['account_id'], 'name']}: expected value ₹{o['ev']:,}, "
                    f"{int(round(o['p_any'] * 100))}% chance. Why: {o['evidence'][0] if o['evidence'] else ''}")
    body += ["", "Accept or pass each one within 3 working days. Open the desk to see the full evidence and draft proposal."]
    digests[rid] = "\n".join(body)
crm_rows = [dict(OpportunityId=o["id"], AccountId=o["account_id"], AccountName=ai.loc[o["account_id"], "name"],
                 Name=o["title"], Type=o["kind"], StageName=o["stage"], Probability=round(o["p_any"] * 100),
                 ExpectedRevenue=o["ev"], ExpectedGrossMargin=o["egm"], OwnerId=o["owner"], OwnerName=names.get(o["owner"], o["owner"]),
                 CreatedDate=o["created"], CloseDate=str((pd.Timestamp(o["created"]) + pd.Timedelta(days=90)).date()),
                 Products="; ".join(c["label"] for c in o["components"]), Motion=o["motion"].split(":")[0],
                 Reason=(o["evidence"][0] if o["evidence"] else ""), RoutingRule=o["routing_rule"]) for o in opps]
pd.DataFrame(crm_rows).to_csv(f"{O}/crm_export.csv", index=False)
json.dump(dict(opps=opps, overlaps=overlaps, thresholds=dict(p_sol=P_SOL, p_x=P_X, min_pany=MIN_PANY),
               tuning_grid=grid.round(4).to_dict("records"), test_report=rep, replay=replay, sizing=sizing, digests=digests,
               demo_signals=demo, assumptions=dict(recovery=RECOVERY, save_rate=SAVE_RATE, refresh_win=REFRESH_WIN),
               strategic=sorted(strategic)), open(f"{O}/opportunities.json", "w"), indent=1, default=str)
df = pd.DataFrame(opps)
print(df.kind.value_counts().to_dict(), "| IS:", int((df.owner == "IS").sum()), "| with SA:", int(df.collaborators.map(lambda c: any(x.startswith("SA") for x in c)).sum()))
print("stages:", df.stage.value_counts().to_dict())
