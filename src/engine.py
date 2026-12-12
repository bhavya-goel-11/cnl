"""Step 2 - Detect the opportunity (v2).
Vectorised features for every (account, product-not-yet-bought) pair, LightGBM,
three-way time split, monthly walk-forward retraining, baselines, and two template
variants (CNL's 8 hand-written templates vs those + templates learned from data).

Timeline: months 0..35 observed, 'today' = 36, horizon = 6 months.
  validation model: trained on cutoffs 8..18, evaluated at 24   (tune thresholds, calibrate)
  test model:       trained on cutoffs 8..24, evaluated at 30   (reported, untouched)
  live model:       trained on cutoffs 8..30, scores at 36
Usage: python engine.py [data_dir] [out_dir]"""
import os, json, sys, os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from catalog import CATEGORIES, SOLUTIONS, VERTICAL_AFFINITY, DIVISIONS
from templates import mine, recovery

D = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/cnl/data"
O = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/cnl/out"
os.makedirs(O, exist_ok=True)
H, TODAY = 6, 36
lines = pd.read_csv(f"{D}/u_lines.csv")
acc_bt = pd.read_csv(f"{D}/u_accounts_bt.csv").fillna({"verticals": ""})
acc_now = pd.read_csv(f"{D}/u_accounts.csv").fillna({"verticals": ""})
sig = pd.read_csv(f"{D}/u_signals.csv").dropna(subset=["account_id"])
inter = pd.read_csv(f"{D}/u_interactions.csv")
CATS = list(CATEGORIES); C = len(CATS); CI = {c: i for i, c in enumerate(CATS)}
DIVS = list(DIVISIONS); DIV_OF = np.array([DIVS.index(CATEGORIES[c][0]) for c in CATS])
A = list(acc_now.account_id); AI = {a: i for i, a in enumerate(A)}; NA = len(A)
KNOWN = {k: v[1] for k, v in SOLUTIONS.items()}
TYPES = sorted(acc_now.type.unique()); REGIONS = sorted(acc_now.region.unique())


def mat(df, val=None):
    M = np.zeros((NA, C))
    ai = df.account_id.map(AI).to_numpy(); ci = df.category.map(CI).to_numpy()
    if val is None:
        M[ai, ci] = 1
    else:
        np.add.at(M, (ai, ci), df[val].to_numpy())
    return M


def coverage(Own, temps):
    """per account x category: max share owned of any template containing that category."""
    if not temps:
        return np.zeros((NA, C)), np.zeros((NA, C))
    Mem = np.zeros((len(temps), C))
    for s, comps in enumerate(temps):
        Mem[s, [CI[c] for c in comps]] = 1
    cov = Own @ Mem.T / Mem.sum(1)[None, :]                       # A x S
    cmax = np.where(Mem.T[None, :, :] > 0, cov[:, None, :], -1).max(2)  # A x C
    npart = ((cov[:, None, :] >= 0.25) & (Mem.T[None, :, :] > 0)).sum(2)
    return np.maximum(cmax, 0), npart


def features(T, accdf):
    past = lines[lines.month < T]
    Own, Own12, Own6 = mat(past), mat(past[past.month >= T - 12]), mat(past[past.month >= T - 6])
    n_own = Own.sum(0); pop = n_own / NA
    cond = (Own.T @ Own) / np.maximum(n_own[:, None], 1)
    lift = cond / np.maximum(pop[None, :], 1e-6)
    assoc = (Own[:, :, None] * cond[None, :, :]).max(1)
    liftm = (Own[:, :, None] * lift[None, :, :]).max(1)
    nrm = np.linalg.norm(Own, axis=1, keepdims=True)
    S = (Own @ Own.T) / np.maximum(nrm @ nrm.T, 1e-9); np.fill_diagonal(S, 0)
    nb = np.argpartition(-S, 20, axis=1)[:, :20]
    w = np.take_along_axis(S, nb, 1)
    knn = (w[:, :, None] * Own[nb]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-9)
    mined = mine(lines, T)
    k12, kp = coverage(Own12, list(KNOWN.values())); k6, _ = coverage(Own6, list(KNOWN.values()))
    m12, mp = coverage(Own12, mined); m6, _ = coverage(Own6, mined)
    g = past.groupby("account_id")
    spend = np.log1p(g.value_inr.sum().reindex(A).fillna(0).to_numpy())
    lastm = g.month.max().reindex(A).fillna(-12).to_numpy(); firstm = g.month.min().reindex(A).fillna(T).to_numpy()
    dl = past.groupby(["account_id", "division"]).month.max().unstack().reindex(index=A, columns=DIVS).to_numpy()
    divlast = dl[:, DIV_OF]
    s3 = sig[(sig.month < T) & (sig.month >= T - 3)]
    sig_n = s3.groupby("account_id").size().reindex(A).fillna(0).to_numpy()
    deal = s3[s3.signal == "Deal registered"].groupby("account_id").size().reindex(A).fillna(0).to_numpy()
    sol_hint = np.zeros((NA, C)); cat_hint = np.zeros((NA, C))
    for r in s3.itertuples():
        i = AI[r.account_id]
        if isinstance(r.hint_solution, str):
            sol_hint[i, [CI[c] for c in KNOWN[r.hint_solution]]] = 1
        if isinstance(r.hint_categories, str):
            cat_hint[i, [CI[c] for c in r.hint_categories.split("|")]] = 1
    i6 = inter[(inter.month < T) & (inter.month >= T - 6)].groupby("account_id").size().reindex(A).fillna(0).to_numpy()
    av = accdf.set_index("account_id").reindex(A)
    vert = av.verticals.fillna("").str.split("|")
    vk = np.array([1 if v and v != [""] else 0 for v in vert])
    vaff = np.zeros((NA, C))
    for i, vs in enumerate(vert):
        for v in vs:
            if v in VERTICAL_AFFINITY:
                for s, comps in KNOWN.items():
                    vaff[i, [CI[c] for c in comps]] += VERTICAL_AFFINITY[v].get(s, 0)
    fut = lines[(lines.month >= T) & (lines.month < T + H)]
    Y = mat(fut) ; FV = mat(fut, "value_inr")
    ii, cc = np.where(Own == 0)
    X = pd.DataFrame(dict(
        account_id=np.array(A)[ii], category=np.array(CATS)[cc], T=T,
        acc_type=pd.Categorical(av.type.to_numpy()[ii], categories=TYPES),
        region=pd.Categorical(av.region.to_numpy()[ii], categories=REGIONS),
        cat_idx=pd.Categorical(cc, categories=range(C)), division_idx=pd.Categorical(DIV_OF[cc], categories=range(len(DIVS))),
        log_spend=spend[ii], n_cats=Own.sum(1)[ii], n_divs=(np.nan_to_num(dl, nan=-1) >= 0).sum(1)[ii],
        recency=(T - lastm)[ii], tenure=(T - firstm)[ii], pop=pop[cc], assoc_max=assoc[ii, cc], lift_max=liftm[ii, cc],
        knn=knn[ii, cc], cov12_known=k12[ii, cc], cov6_known=k6[ii, cc], npart_known=kp[ii, cc],
        cov12_mined=m12[ii, cc], cov6_mined=m6[ii, cc], npart_mined=mp[ii, cc],
        has_div_rel=(~np.isnan(divlast[ii, cc])).astype(int), div_recency=np.nan_to_num(T - divlast[ii, cc], nan=99),
        sig_n3=sig_n[ii], deal3=deal[ii], sig_sol_hint=sol_hint[ii, cc], sig_cat_hint=cat_hint[ii, cc],
        vert_aff=vaff[ii, cc], vert_known=vk[ii], inter6=i6[ii],
        label=Y[ii, cc].astype(int), fut_value=FV[ii, cc]))
    return X, mined


BASE = ["acc_type", "region", "cat_idx", "division_idx", "log_spend", "n_cats", "n_divs", "recency", "tenure", "pop",
        "assoc_max", "lift_max", "knn", "has_div_rel", "div_recency", "sig_n3", "deal3", "sig_sol_hint", "sig_cat_hint",
        "vert_aff", "vert_known", "inter6"]
VARIANTS = {"known": BASE + ["cov12_known", "cov6_known", "npart_known"],
            "learned": BASE + ["cov12_known", "cov6_known", "npart_known", "cov12_mined", "cov6_mined", "npart_mined"]}
CATF = ["acc_type", "region", "cat_idx", "division_idx"]
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=80, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, seed=7)

cutoffs = list(range(8, 31, 2)) + [25, 27, 29]
FE, MINED = {}, {}
for T in sorted(cutoffs) + [TODAY]:
    FE[T], MINED[T] = features(T, acc_now if T == TODAY else acc_bt)
    print(f"features T={T}: rows {len(FE[T])}, positives {FE[T].label.mean():.4f}, mined templates {len(MINED[T])}", flush=True)


def train(ts, feats):
    X = pd.concat([FE[t] for t in ts], ignore_index=True)
    return lgb.train(PARAMS, lgb.Dataset(X[feats], X.label, categorical_feature=CATF), num_boost_round=500)


def topk(df, score, k=3):
    out = dict(auc=roc_auc_score(df.label, df[score]))
    g = df.sort_values(score, ascending=False).groupby("account_id")
    n = hits = prec = rec = 0
    vcap = 0.0
    for _, x in g:
        if x.label.sum() == 0:
            continue
        top = x.head(k); h = top.label.sum(); n += 1
        hits += h > 0; prec += h / k; rec += h / x.label.sum(); vcap += top.fut_value.sum()
    out.update({"hit_rate@3": hits / n, "precision@3": prec / n, "recall@3": rec / n,
                "value_captured@3": vcap / df.fut_value.sum(), "buying_accounts": n})
    q = df[score].quantile(0.9)
    out["top_decile_lift"] = df[df[score] >= q].label.mean() / df.label.mean()
    return {a: round(float(b), 3) for a, b in out.items()}


res = {}
# validation + test models for both variants
for var, feats in VARIANTS.items():
    mv = train(range(8, 19, 2), feats); FE[24]["p_val_" + var] = mv.predict(FE[24][feats])
    mt = train(range(8, 25, 2), feats); FE[30]["p_" + var] = mt.predict(FE[30][feats])
    res[var] = dict(validation=topk(FE[24], "p_val_" + var), test=topk(FE[30], "p_" + var))
    print(var, "test:", res[var]["test"], flush=True)

test = FE[30]
rng = np.random.default_rng(0)
test["p_random"] = rng.random(len(test))
base = {"Random pick": "p_random", "Most popular product": "pop", "Similar accounts": "knn", "Association rules": "assoc_max"}
bt = {k: topk(test, v) for k, v in base.items()}
bt["Engine, CNL templates only"] = res["known"]["test"]
bt["Engine, + learned templates"] = res["learned"]["test"]
print(pd.DataFrame(bt).T.to_string())

# pick the template variant on VALIDATION, never on test
CHOSEN = max(res, key=lambda v: (res[v]["validation"]["hit_rate@3"], res[v]["validation"]["auc"]))
print("chosen variant (validation):", CHOSEN, {v: res[v]["validation"]["hit_rate@3"] for v in res})
bt["Our engine"] = res[CHOSEN]["test"]
pos = pd.concat([FE[t] for t in range(8, 25, 2)]); pos = pos[pos.label == 1]
dv_t = pos.groupby(["category", "acc_type"], observed=True).fut_value.median(); dv_c = pos.groupby("category").fut_value.median()
def deal_value(df):
    return np.array([dv_t.get((c, t), dv_c.get(c, CATEGORIES[c][2] * 5)) for c, t in zip(df.category, df.acc_type)])
test["ev"] = test["p_" + CHOSEN] * deal_value(test)
bt["Engine, ranked by expected value"] = topk(test, "ev")

# calibration on test
test["bucket"] = pd.qcut(test["p_" + CHOSEN].rank(method="first"), 10, labels=False)
calib = test.groupby("bucket").agg(pred=("p_" + CHOSEN, "mean"), obs=("label", "mean")).round(4)

# monthly walk-forward: retrain each month on everything whose labels are already known
wf = []
for c in ([] if os.environ.get('SKIP_WF') else range(24, 31)):
    tr = [t for t in range(8, c - H + 1, 2)]
    m = train(tr, VARIANTS[CHOSEN])
    s = FE[c].assign(p=m.predict(FE[c][VARIANTS[CHOSEN]]))
    r = topk(s, "p"); r.update(cutoff=c); wf.append(r)
    print("walk-forward", c, r["auc"], r["hit_rate@3"], flush=True)

# live model
mlive = train(range(8, 31, 2), VARIANTS[CHOSEN])
now = FE[TODAY]
now["p"] = mlive.predict(now[VARIANTS[CHOSEN]]); now["deal_value"] = deal_value(now); now["ev"] = now.p * now.deal_value
FE[24]["p"] = FE[24]["p_val_" + CHOSEN]; FE[24]["deal_value"] = deal_value(FE[24]); FE[24]["ev"] = FE[24].p * FE[24].deal_value
test["p"] = test["p_" + CHOSEN]; test["deal_value"] = deal_value(test)

imp = pd.Series(mlive.feature_importance("gain"), index=VARIANTS[CHOSEN]); imp = (imp / imp.sum()).sort_values(ascending=False).round(3)
truth_t = {k: v for k, v in KNOWN.items()}
try:
    truth_t.update(json.load(open(f"{D}/truth_hidden_templates.json")))
except FileNotFoundError:
    pass
rec = recovery(MINED[30], truth_t)
FE[24].to_csv(f"{O}/scores_val.csv", index=False)
test.to_csv(f"{O}/scores_test.csv", index=False)
now.to_csv(f"{O}/scores_now.csv", index=False)
json.dump(dict(backtest=bt, variants=res, chosen_variant=CHOSEN, calibration=calib.reset_index().to_dict("records"), walk_forward=wf,
               importance=imp.to_dict(), mined_now=MINED[TODAY], mined_test=MINED[30], template_recovery=rec,
               test_rows=len(test), test_pos_rate=float(test.label.mean())),
          open(f"{O}/backtest.json", "w"), indent=1)
print("recovery", rec)
print(imp.head(12).to_string())

# ---------------------------------------------------------------- save the live model (for reason codes) and precompute live-signal what-ifs
mlive.save_model(f"{O}/model_live.txt")
json.dump(dict(features=VARIANTS[CHOSEN], catf=CATF), open(f"{O}/model_live_meta.json", "w"))
from catalog import SOLUTIONS as _SOL
past = lines[lines.month >= TODAY - 12]
own12 = past.groupby("account_id").category.agg(set)
owned_all = lines.groupby("account_id").category.agg(set)
pnow = now.set_index(["account_id", "category"]).p
acc_t = acc_now.set_index("account_id").type
cands = []
for a in A:
    o12 = own12.get(a, set()); oall = owned_all.get(a, set())
    for s, (sname, comps) in _SOL.items():
        have = [c for c in comps if c in o12]
        miss = [c for c in comps if c not in oall]
        if have and len(miss) >= 3 and max(pnow.get((a, c), 0) for c in miss) < 0.08:
            cands.append((a, s, have, miss))
picked, seen_t = [], set()
rng2 = np.random.default_rng(5)
for i in rng2.permutation(len(cands)):
    a, s, have, miss = cands[i]
    if acc_t[a] in seen_t:
        continue
    seen_t.add(acc_t[a]); picked.append((a, s, have, miss))
    if len(picked) == 3:
        break
whatif = []
for a, s, have, miss in picked:
    hint = "|".join(miss[:3])
    extra = pd.DataFrame([dict(date="2026-11-27", month=TODAY - 1, gstin=None, portal_company_name=None, signal="Deal registered",
                               hint_solution=None, hint_categories=hint, account_id=a)])
    sig_backup = sig
    sig = pd.concat([sig_backup, extra], ignore_index=True)
    Xw, _ = features(TODAY, acc_now)
    sig = sig_backup
    Xw = Xw[Xw.account_id == a].copy()
    Xw["p"] = mlive.predict(Xw[VARIANTS[CHOSEN]])
    before = now[now.account_id == a].set_index("category").p
    whatif.append(dict(account_id=a, solution=s, signal=dict(signal="Deal registered", hint_categories=hint),
                       before={c: round(float(before.get(c, 0)), 4) for c in Xw.category},
                       after={c: round(float(p), 4) for c, p in zip(Xw.category, Xw.p)}))
    print("what-if", a, acc_t[a], s, {c: (round(float(before.get(c, 0)), 3), round(float(Xw.set_index('category').p[c]), 3)) for c in miss[:3]})
json.dump(whatif, open(f"{O}/whatif.json", "w"), indent=1)
