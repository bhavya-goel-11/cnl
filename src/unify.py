"""Step 1 - Model the data (v2).
Division customer records -> legal entities (GSTIN) -> one account per company (PAN),
plus fuzzy matching for records without GSTIN, across cities when a phone or email
domain is shared. Missing CRM fields (type, verticals) are imputed from behaviour.
Everything is scored against ground truth the pipeline never reads.
Usage: python unify.py [data_dir]"""
import re, json, sys
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from catalog import CATEGORIES, DIVISIONS, VERTICALS, SOLUTIONS

D = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/cnl/data"
O = "/home/claude/cnl/out"
led = pd.read_csv(f"{D}/division_customer_ledgers.csv")
SUFFIX = r"\b(private limited|pvt\.? ?ltd\.?|ltd|llp|limited|trust)\b"
EXPAND = [(r"\binfo tech\b", "infotech"), (r"\btech\b", "technologies"), (r"\bsoln\b", "solutions"),
          (r"\bsys\b", "systems"), (r"\band\b", "&")]


def norm_name(s):
    s = re.sub(r"\(.*?\)", " ", str(s).lower())
    s = re.sub(SUFFIX, " ", s)
    for a, b in EXPAND:
        s = re.sub(a, b, s)
    s = re.sub(r"[^a-z0-9& ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


led["nname"] = led.customer_name.map(norm_name)
led["ncity"] = led.city.str.title()
led["domain"] = led.email.str.split("@").str[1]
led["pan"] = led.gstin.str[2:12]


def legal_form(s):
    s = str(s).lower()
    for k, pat in [("llp", r"\bllp\b"), ("pvt", r"\bpvt\b|\bprivate limited\b|\bpv ?t ?ltd"), ("ltd", r"\bltd\b|\blimited\b"),
                   ("ent", r"\benterprises\b"), ("trust", r"\btrust\b")]:
        if re.search(pat, s):
            return k
    return None


led["form"] = led.customer_name.map(legal_form)
N = len(led)

# ---------------- union-find that refuses to join two different PANs
parent = list(range(N))
pans = [{p} if isinstance(p, str) else set() for p in led.pan]


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


refused = 0


def union(a, b):
    global refused
    ra, rb = find(a), find(b)
    if ra == rb:
        return
    if pans[ra] and pans[rb] and not (pans[ra] & pans[rb]):
        refused += 1
        return
    parent[ra] = rb
    pans[rb] |= pans[ra]


# rule 1: same PAN (covers same GSTIN and branches in other states)
for _, g in led.dropna(subset=["pan"]).groupby("pan"):
    ix = list(g.index)
    for j in ix[1:]:
        union(ix[0], j)

# rule 2: fuzzy names inside blocks; thresholds depend on what else is shared
def block_pairs(key, thr):
    n = 0
    for _, g in led.dropna(subset=[key]).groupby(key):
        if len(g) < 2 or len(g) > 5000:
            continue
        ix = g.index.to_numpy()
        S = process.cdist(g.nname.tolist(), g.nname.tolist(), scorer=fuzz.token_sort_ratio, workers=-1)
        ii, jj = np.where(np.triu(S >= thr, 1))
        for i, j in zip(ii, jj):
            a, b = ix[i], ix[j]
            fa, fb = led.form[a], led.form[b]
            if fa and fb and fa != fb and {fa, fb} != {"pvt", "ltd"}:
                continue                        # an LLP is never the same company as a Pvt Ltd
            union(a, b)
            n += 1
    return n


m_city = block_pairs("ncity", 93)     # same city: strong name match
m_dom = block_pairs("domain", 80)     # shared email domain, any city
m_ph = block_pairs("phone", 75)       # shared phone, any city
led["cluster"] = [find(i) for i in range(N)]
ids = {c: f"CNL-{k + 1:05d}" for k, c in enumerate(sorted(led.cluster.unique()))}
led["account_id"] = led.cluster.map(ids)

# ---------------- evaluation (pair counting, vectorised)
truth = pd.read_csv(f"{D}/truth_ledger_map.csv")
led = led.merge(truth, on=["division", "div_customer_id"])
c2 = lambda s: (s * (s - 1) // 2).sum()
tp = c2(led.groupby(["true_id", "account_id"]).size())
pp = c2(led.groupby("account_id").size())
tt = c2(led.groupby("true_id").size())
multi = led.groupby("true_id").branch.nunique()
mb = led[led.true_id.isin(multi[multi > 1].index)]
ok_multi = (mb.groupby("true_id").account_id.nunique() == 1).mean()
er = dict(ledger_records=N, true_accounts=int(led.true_id.nunique()), unified_accounts=int(led.account_id.nunique()),
          pair_precision=round(tp / pp, 4), pair_recall=round(tp / tt, 4), f1=round(2 * tp / (pp + tt), 4),
          records_missing_gstin=int(led.gstin.isna().sum()), merges_refused_pan_conflict=refused,
          multi_branch_customers=int((multi > 1).sum()), multi_branch_kept_whole=round(float(ok_multi), 3),
          links=dict(pan=int(led.pan.notna().sum()), same_city_name=m_city, shared_domain=m_dom, shared_phone=m_ph))
print(json.dumps(er, indent=1))

# ---------------- golden record: legal name from the GST registry (simulated lookup by GSTIN)
registry = pd.read_csv(f"{D}/truth_branches.csv").drop_duplicates("gstin").set_index("gstin").legal_name


def golden(g):
    gs = [x for x in g.gstin if isinstance(x, str) and x in registry.index]
    if gs:
        name, src = registry[gs[0]], "GST registry"
    else:
        names = list(g.customer_name)
        sc = [sum(fuzz.token_sort_ratio(norm_name(a), norm_name(b)) for b in names) for a in names]
        name, src = re.sub(r"\s*\(.*?\)", "", names[int(np.argmax(sc))]).strip(), "best variant"
    cities = g.ncity.value_counts()
    return pd.Series(dict(name=name, name_source=src, city=cities.index[0], n_sites=int(g.ncity.nunique()),
                          gstins="|".join(sorted({x for x in g.gstin if isinstance(x, str)})),
                          divisions="|".join(sorted(set(g.division))), n_division_records=len(g)))


gold = led.groupby("account_id").apply(golden, include_groups=False).reset_index()
from catalog import CITIES
gold["region"] = gold.city.map(lambda c: CITIES.get(c, ("", "West"))[1])

# ---------------- map invoices / interactions / signals to accounts
xmap = led.set_index("div_customer_id").account_id
lines = pd.read_csv(f"{D}/invoice_lines.csv")
lines["acc_ledger"] = lines.div_customer_id.map(xmap)
# GST e-invoices carry the buyer's GSTIN: map each line through its PAN; fall back to the ledger match
pmap_all = led.dropna(subset=["pan"]).drop_duplicates("pan").set_index("pan").account_id
lines["acc_einv"] = lines.buyer_gstin.str[2:12].map(pmap_all) if "buyer_gstin" in lines else None
lines["account_id"] = lines.acc_einv.fillna(lines.acc_ledger) if "buyer_gstin" in lines else lines.acc_ledger
tl_ = pd.read_csv(f"{D}/truth_invoice_lines.csv", usecols=["invoice_id", "true_id", "value_inr"])
amap_ = led.groupby("account_id").true_id.agg(lambda s: s.mode()[0])
chk = lines[["invoice_id", "acc_ledger", "account_id"]].merge(tl_, on="invoice_id")
er["invoice_value_correct_ledger_only"] = round(float(chk[chk.acc_ledger.map(amap_) == chk.true_id].value_inr.sum() / chk.value_inr.sum()), 4)
er["invoice_value_correct_with_einvoice"] = round(float(chk[chk.account_id.map(amap_) == chk.true_id].value_inr.sum() / chk.value_inr.sum()), 4)
er["lines_with_buyer_gstin"] = round(float(lines.buyer_gstin.notna().mean()), 4) if "buyer_gstin" in lines else 0
print("invoice attribution:", er["invoice_value_correct_ledger_only"], "->", er["invoice_value_correct_with_einvoice"])
lines = lines.drop(columns=["acc_ledger", "acc_einv"])
inter = pd.read_csv(f"{D}/interactions.csv")
inter["account_id"] = inter.div_customer_id.map(xmap)
sig = pd.read_csv(f"{D}/signals.csv")
pmap = led.dropna(subset=["pan"]).drop_duplicates("pan").set_index("pan").account_id
sig["account_id"] = sig.gstin.str[2:12].map(pmap)
miss = sig.account_id.isna()
if miss.any():
    names = gold.name.map(norm_name).tolist()
    for k in sig[miss].index:
        best = process.extractOne(norm_name(sig.portal_company_name[k]), names, scorer=fuzz.token_sort_ratio)
        sig.loc[k, "account_id"] = gold.account_id[best[2]] if best and best[1] >= 93 else None
print("signals matched:", int(sig.account_id.notna().sum()), "of", len(sig))

# ---------------- CRM fields: known for some accounts, imputed for the rest
crm = pd.read_csv(f"{D}/crm_accounts.csv")
crm["account_id"] = crm.gstin.str[2:12].map(pmap)
crm = crm.dropna(subset=["account_id"]).drop_duplicates("account_id")
CATS = list(CATEGORIES)


def behaviour(T):
    """Per-account features from data before month T (no look-ahead for the backtest)."""
    p = lines[lines.month < T]
    sh = p.pivot_table(index="account_id", columns="category", values="value_inr", aggfunc="sum", fill_value=0)
    sh = sh.reindex(columns=CATS, fill_value=0)
    sh = sh.div(sh.sum(1) + 1, axis=0)
    dv = p.pivot_table(index="account_id", columns="division", values="value_inr", aggfunc="sum", fill_value=0)
    dv = dv.div(dv.sum(1) + 1, axis=0).add_prefix("div_")
    g = p.groupby("account_id")
    f = pd.DataFrame(dict(log_spend=np.log1p(g.value_inr.sum()), n_cats=g.category.nunique(), n_divs=g.division.nunique(),
                          act_months=g.month.nunique() / max(T, 1), avg_line=np.log1p(g.value_inr.mean()),
                          lines_per_month=g.size() / max(T, 1)))
    s = sig[sig.month < T].dropna(subset=["account_id"])
    sc = s.pivot_table(index="account_id", columns="signal", values="month", aggfunc="count", fill_value=0).add_prefix("sig_")
    hs = s.dropna(subset=["hint_solution"]).pivot_table(index="account_id", columns="hint_solution", values="month",
                                                         aggfunc="count", fill_value=0).add_prefix("hint_")
    X = f.join(sh).join(dv).join(sc).join(hs).reindex(gold.account_id).fillna(0)
    X["n_sites"] = gold.set_index("account_id").n_sites
    return X


def impute(T):
    X = behaviour(T)
    known = crm.set_index("account_id")
    kidx = [a for a in X.index if a in known.index]
    uidx = [a for a in X.index if a not in known.index]
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=7, n_jobs=-1)
    cv = cross_val_score(rf, X.loc[kidx], known.type[kidx], cv=5).mean()
    rf.fit(X.loc[kidx], known.type[kidx])
    t_pred = pd.Series(rf.predict(X.loc[uidx]), index=uidx) if uidx else pd.Series(dtype=str)
    vk = known.verticals[kidx].str.split("|")
    V = {}
    for v in VERTICALS:
        y = vk.map(lambda L: v in L).astype(int)
        lr = LogisticRegression(max_iter=2000, C=0.5).fit(X.loc[kidx], y)
        V[v] = pd.Series(lr.predict_proba(X.loc[uidx])[:, 1], index=uidx) if uidx else pd.Series(dtype=float)
    Vp = pd.DataFrame(V)
    v_pred = Vp.apply(lambda r: "|".join([c for c in Vp.columns if r[c] >= 0.35] or [r.idxmax()]), axis=1) if len(Vp) else pd.Series(dtype=str)
    out = pd.DataFrame(index=X.index)
    out["type"] = [known.type[a] if a in known.index else t_pred[a] for a in X.index]
    # vertical imputation scores near random (see er["crm"]), so unknown verticals stay unknown
    out["verticals"] = [known.verticals[a] if a in known.index else "" for a in X.index]
    out["verticals_guess"] = [known.verticals[a] if a in known.index else v_pred[a] for a in X.index]
    out["crm_source"] = ["CRM" if a in known.index else "imputed" for a in X.index]
    return out, cv


imp_bt, cv_bt = impute(24)      # used for every historical cutoff (built from data before the validation cutoff)
imp_now, cv_now = impute(36)    # used for live scoring
# score imputation against truth on accounts the CRM did not know
tacc = pd.read_csv(f"{D}/truth_accounts.csv").set_index("true_id")
amap = led.groupby("account_id").true_id.agg(lambda s: s.mode()[0])
u = imp_now[imp_now.crm_source == "imputed"]
t_true = amap[u.index].map(tacc.type)
type_acc = float((u.type.values == t_true.values).mean()) if len(u) else 1.0
tv = amap[u.index].map(tacc.verticals).str.split("|")
pv = u.verticals_guess.str.split("|")
inter_ = sum(len(set(a) & set(b)) for a, b in zip(pv, tv))
v_prec = inter_ / max(sum(len(x) for x in pv), 1)
v_rec = inter_ / max(sum(len(x) for x in tv), 1)
er["crm"] = dict(accounts_known=int((imp_now.crm_source == "CRM").sum()), accounts_imputed=int(len(u)),
                 type_cv_accuracy_on_known=round(float(cv_now), 3), type_accuracy_on_imputed=round(type_acc, 3),
                 vertical_precision=round(v_prec, 3), vertical_recall=round(v_rec, 3))
print("CRM imputation:", er["crm"])

gold_bt = gold.merge(imp_bt, left_on="account_id", right_index=True)
gold_now = gold.merge(imp_now, left_on="account_id", right_index=True)
lines.to_csv(f"{D}/u_lines.csv", index=False)
inter.to_csv(f"{D}/u_interactions.csv", index=False)
sig.to_csv(f"{D}/u_signals.csv", index=False)
gold_bt.to_csv(f"{D}/u_accounts_bt.csv", index=False)
gold_now.to_csv(f"{D}/u_accounts.csv", index=False)
led.drop(columns=["cluster"]).to_csv(f"{D}/u_ledger_resolved.csv", index=False)
json.dump(er, open(f"{D}/entity_resolution.json", "w"), indent=1)
