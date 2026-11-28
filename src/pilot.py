"""Pilot sizing: how many accounts are needed to detect a lift, and what the pilot must earn to pay back.

Outcome: new-product revenue per account over 6 months (products the account had never bought).
Variance reduction (CUPED): adjust by the same metric in the previous 6 months.
Power is checked by simulation on the realistic synthetic accounts (bootstrap + injected lift)."""
import json, sys
import numpy as np
import pandas as pd
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/cnl/data"
O = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/cnl/out"
L = pd.read_csv(f"{D}/u_lines.csv")
acc = pd.read_csv(f"{D}/u_accounts.csv")
rng = np.random.default_rng(3)


def new_rev(T):
    before = L[L.month < T].groupby("account_id").category.agg(set)
    w = L[(L.month >= T) & (L.month < T + 6)]
    w = w[[c not in before.get(a, set()) for a, c in zip(w.account_id, w.category)]]
    return w.groupby("account_id").value_inr.sum().reindex(acc.account_id).fillna(0)


def new_div(T):
    before = L[L.month < T].groupby("account_id").division.agg(set)
    w = L[(L.month >= T) & (L.month < T + 6)]
    hit = {a for a, d in zip(w.account_id, w.division) if d not in before.get(a, set())}
    return pd.Series([1.0 if a in hit else 0.0 for a in acc.account_id], index=acc.account_id)


Y, X = new_rev(30), new_rev(24)
cap = Y.quantile(0.99); Y = Y.clip(upper=cap); X = X.clip(upper=X.quantile(0.99))
rho = np.corrcoef(X, Y)[0, 1]
theta = np.cov(X, Y)[0, 1] / X.var()
Yc = Y - theta * (X - X.mean())
B = new_div(30)
alpha, power, share = 0.10, 0.80, 0.70
z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)


def n_needed(sd, delta):
    return int(np.ceil(z ** 2 * sd ** 2 * (1 / share + 1 / (1 - share)) / delta ** 2))


out = dict(alpha=alpha, power=power, treatment_share=share, outcome_mean_inr=round(float(Y.mean())),
           outcome_sd_inr=round(float(Y.std())), cuped_rho=round(float(rho), 3),
           new_division_rate=round(float(B.mean()), 3))
for lift in (0.10, 0.15, 0.20):
    d = lift * Y.mean()
    out[f"accounts_needed_lift_{int(lift * 100)}"] = n_needed(Y.std(), d)
    out[f"accounts_needed_lift_{int(lift * 100)}_cuped"] = n_needed(Yc.std(), d)
out["accounts_needed_new_division_+3pp"] = n_needed(np.sqrt(B.mean() * (1 - B.mean())), 0.03)


def sim_power(n, lift, reps=400):
    """bootstrap n accounts, 70/30 split, add lift to treatment, CUPED-adjusted Welch t-test."""
    hits = 0
    ys, xs = Y.to_numpy(), X.to_numpy()
    for _ in range(reps):
        ix = rng.integers(0, len(ys), n)
        y, x = ys[ix].copy(), xs[ix]
        t = rng.random(n) < share
        y[t] *= 1 + lift
        th = np.cov(x, y)[0, 1] / max(x.var(), 1e-9)
        yc = y - th * (x - x.mean())
        hits += stats.ttest_ind(yc[t], yc[~t], equal_var=False).pvalue < alpha
    return hits / reps


regions = acc.region.value_counts().to_dict()
ws = int(regions.get("West", 0) + regions.get("South", 0))
out["accounts_west_south_in_sample"] = ws
out["simulated_power_west_south_15pct"] = sim_power(ws, 0.15)
out["simulated_power_all_regions_15pct"] = sim_power(len(acc), 0.15)

# cost and break-even: 6-month running cost from published prices (annual salaries halved), low and high case;
# planned on the HIGH case. Margin: CNL FY26 media release, EBITDA Rs 104.00 Cr on total income Rs 2,717.51 Cr.
USD_INR = 95.0                       # Wise mid-market, Nov 2026
COST_SRC = {
    "Data analyst": (653890 / 2, 940986 / 2, "Indeed India, 2026: average Rs 6,53,890; senior Rs 9,40,986 per year"),
    "Inside sales executive": (277000 / 2, 966000 / 2, "Payscale India, 2026: 25th-75th percentile Rs 2.77-9.66 L per year"),
    "Cloud: app server + database": (0.202 * 730 * 6 * USD_INR, (0.202 * 730 + 369) * 6 * USD_INR,
                                     "AWS Mumbai on-demand: EC2 m6i.xlarge $0.202/h (DoiT); RDS db.m6i.xlarge $369/month (Bytebase)"),
}
cost = {k: int(v[1]) for k, v in COST_SRC.items()}
total = sum(cost.values())
ebitda_margin = 104.00 / 2717.51
out["cost_lines"] = {k: dict(low=int(v[0]), high=int(v[1]), source=v[2]) for k, v in COST_SRC.items()}
out["pilot_cost_low_inr"] = int(sum(v[0] for v in COST_SRC.values()))
out["breakeven_low_inr"] = int(out["pilot_cost_low_inr"] / ebitda_margin)
out["cost_assumptions_inr"] = cost
out["pilot_cost_inr"] = total
out["ebitda_margin"] = round(ebitda_margin, 4)
out["breakeven_incremental_revenue_inr"] = int(total / ebitda_margin)
out["gate_3x_incremental_revenue_inr"] = int(3 * total / ebitda_margin)
print(json.dumps(out, indent=1))
json.dump(out, open(f"{O}/pilot.json", "w"), indent=1)

# ---------------------------------------------------------------- redesign: primary metric = purchase rate of FLAGGED products
# Unit of randomisation is still the account; the outcome is whether each product the engine flagged
# for that account is bought within 6 months. Much less noisy than total revenue per account.
thr = json.load(open(f"{O}/opportunities.json"))["thresholds"]
S = pd.read_csv(f"{O}/scores_test.csv")
F = pd.read_csv(f"{O}/test_flagged.csv").merge(S[["account_id", "category", "label"]], on=["account_id", "category"])[["account_id", "label"]]
p0 = float(F.label.mean())
per_acc = F.groupby("account_id").label.agg(["sum", "count"])
flag_accounts = len(per_acc)


def sim_power_pairs(n_acc, rel_lift, reps=400):
    hits_ = 0
    s_, c_ = per_acc["sum"].to_numpy(), per_acc["count"].to_numpy()
    for _ in range(reps):
        ix = rng.integers(0, len(s_), n_acc)
        s, c = s_[ix].astype(float), c_[ix]
        t = rng.random(n_acc) < share
        # each not-bought flagged product in treatment converts with prob that lifts the rate by rel_lift
        q = p0 * rel_lift / (1 - p0)
        s[t] += rng.binomial(c[t] - s_[ix][t], q)
        r = s / c
        hits_ += stats.ttest_ind(r[t], r[~t], equal_var=False).pvalue < alpha
    return hits_ / reps


share_flag = flag_accounts / len(acc)
out2 = dict(primary_metric="Purchase rate of engine-flagged products within 6 months, treatment vs control",
            flagged_products_per_6m=int(len(F)), accounts_with_flags=flag_accounts, share_accounts_flagged=round(share_flag, 3),
            baseline_conversion=round(p0, 3))
for lift in (0.15, 0.25):
    for name, n in (("west_south", int(ws * share_flag)), ("all_regions", flag_accounts)):
        out2[f"power_{name}_rel_lift_{int(lift * 100)}"] = sim_power_pairs(n, lift)
# accounts with flags needed for 80% power at +25% relative
for n in (300, 500, 800, 1200, 1600, 2400):
    if sim_power_pairs(n, 0.25, 300) >= 0.8:
        out2["flagged_accounts_needed_rel_lift_25"] = n
        break
out.update(redesign=out2)
print(json.dumps(out2, indent=1))
json.dump(out, open(f"{O}/pilot.json", "w"), indent=1)

# ---------------------------------------------------------------- sharper test: pooled conversion, cluster-robust SE, 50/50 split
def sim_power_pooled(n_acc, rel_lift, split=0.5, reps=400, runs=1):
    """runs = number of monthly engine runs whose flags accumulate (each adds a fresh draw of flagged products)."""
    s_, c_ = per_acc["sum"].to_numpy(), per_acc["count"].to_numpy()
    q = p0 * rel_lift / (1 - p0)
    hits_ = 0
    for _ in range(reps):
        S_tot = np.zeros(n_acc); C_tot = np.zeros(n_acc)
        t = rng.random(n_acc) < split
        for _r in range(runs):
            ix = rng.integers(0, len(s_), n_acc)
            s, c = s_[ix].astype(float), c_[ix].astype(float)
            s[t] += rng.binomial((c[t] - s[t]).astype(int), q)
            S_tot += s; C_tot += c
        def ratio(m):
            return S_tot[m].sum() / C_tot[m].sum()
        def var(m):                                   # cluster-robust (delta method) variance of a ratio
            r = ratio(m); e = S_tot[m] - r * C_tot[m]
            return (e ** 2).sum() / C_tot[m].sum() ** 2
        zstat = (ratio(t) - ratio(~t)) / np.sqrt(var(t) + var(~t))
        hits_ += abs(zstat) > stats.norm.ppf(1 - alpha / 2)
    return hits_ / reps


curve = {}
for n in (400, 600, 800, 1000, 1200, 1600):
    curve[n] = dict(one_run=sim_power_pooled(n, 0.25), three_runs=sim_power_pooled(n, 0.25, runs=3))
out["redesign"]["pooled_power_curve_rel_lift_25"] = curve
need1 = next((n for n, v in curve.items() if v["one_run"] >= 0.8), None)
need3 = next((n for n, v in curve.items() if v["three_runs"] >= 0.8), None)
out["redesign"]["flagged_accounts_needed_one_run"] = need1
out["redesign"]["flagged_accounts_needed_three_runs"] = need3
out["redesign"]["active_accounts_needed_three_runs"] = int(np.ceil(need3 / share_flag)) if need3 else None
print(json.dumps({k: out["redesign"][k] for k in ["pooled_power_curve_rel_lift_25", "flagged_accounts_needed_one_run",
                                                   "flagged_accounts_needed_three_runs", "active_accounts_needed_three_runs"]}, indent=1))
json.dump(out, open(f"{O}/pilot.json", "w"), indent=1)

# ---------------------------------------------------------------- 90-day outcome window (fits a 6-month pilot: flags in months 1-3, read out by month 6)
f90 = L[(L.month >= 30) & (L.month < 33)]
b90 = set(zip(f90.account_id, f90.category))
F90 = pd.read_csv(f"{O}/test_flagged.csv")
F90["label"] = [int((a, c) in b90) for a, c in zip(F90.account_id, F90.category)]
p0 = float(F90.label.mean())
per_acc = F90.groupby("account_id").label.agg(["sum", "count"])
curve90 = {}
for n in (400, 600, 800, 1000, 1200):
    curve90[n] = sim_power_pooled(n, 0.25, runs=3)
need90 = next((n for n, v in curve90.items() if v >= 0.8), None)
out["redesign"].update(baseline_conversion_90d=round(p0, 3), pooled_power_90d_three_runs_rel_lift_25=curve90,
                       flagged_accounts_needed_90d_three_runs=need90,
                       active_accounts_needed_90d_three_runs=int(np.ceil(need90 / share_flag)) if need90 else None)
print(json.dumps({k: out["redesign"][k] for k in ["baseline_conversion_90d", "pooled_power_90d_three_runs_rel_lift_25",
                                                   "flagged_accounts_needed_90d_three_runs", "active_accounts_needed_90d_three_runs"]}, indent=1))
json.dump(out, open(f"{O}/pilot.json", "w"), indent=1)

# ---------------------------------------------------------------- guardrails and recurring baselines
up = json.load(open(f"{O}/upsell.json"))
ann_share = float(L[L.annuity].value_inr.sum() / L.value_inr.sum())
out["recurring_baselines"] = dict(annuity_share_of_revenue=round(ann_share, 4), addon_attach_rate=up["attach_overall"],
                                  renewal_rate=up["renewal"]["base_rate"])
out["guardrails"] = [
    dict(name="Effort diversion", check="Control accounts' revenue vs their own previous year and vs other reps' accounts (difference-in-differences)",
         why="Reps who chase flagged accounts may neglect the rest; that would inflate the measured lift"),
    dict(name="Pull-forward", check="Keep measuring both groups for 6 months after the pilot",
         why="A purchase brought forward is not a new purchase"),
    dict(name="Discounting", check="Gross margin per deal, treatment vs control",
         why="Reps may discount to close flagged deals"),
    dict(name="Partner trust", check="Partner complaints and deal-registration conflicts",
         why="Selling solutions must not undercut partners on their own customers"),
    dict(name="Permanent holdout", check="10% of accounts stay engine-scored but untouched after the pilot",
         why="Keeps measuring true lift and gives unbiased data for monthly retraining"),
]
json.dump(out, open(f"{O}/pilot.json", "w"), indent=1)
print("recurring baselines:", out["recurring_baselines"])
