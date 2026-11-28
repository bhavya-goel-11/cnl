"""Real-data check: the engine's cross-sell model on real B2B invoices (UCI Online Retail II).

A UK gift-ware wholesaler, Dec 2009 - Dec 2011; its customers are mostly businesses that resell.
Same question as for CNL: which product categories will an account buy next that it has never bought?
Same model settings and purchase-history features as engine.py. What the real log does not have
(divisions, signals, CRM type, industry) is left out, so this tests the core of the engine only.

Usage: python real_check.py <retail.csv from the UCI workbook> <out_dir>
Source: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
"""
import json, re, sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score

SRC, O = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(7)

# Product categories from description keywords, first match wins. Written before looking at any results.
RULES = [
    ("christmas", r"CHRISTMAS|XMAS|ADVENT|SANTA|REINDEER|SNOWFLAKE|BAUBLE|NATIVITY"),
    ("candles", r"CANDLE|T-LIGHT|TEALIGHT|TEA LIGHT|LANTERN|INCENSE|OIL BURNER"),
    ("lights", r"LIGHTS?\b|\bLED\b|LAMP|FAIRY"),
    ("hot_water_bottles", r"HOT WATER|HAND WARMER|WARMER"),
    ("cake_baking", r"CAKE|BAKING|CUPCAKE|MOULD|BAKELIKE|ICING|PUDDING"),
    ("lunch_picnic", r"LUNCH|PICNIC|SNACK|FLASK|BOTTLE"),
    ("bags", r"\bBAGS?\b|SHOPPER|TOTE|SACK"),
    ("tableware", r"TEACUP|SAUCER|TEAPOT|\bMUGS?\b|\bCUPS?\b|PLATE|BOWL|JUG|CUTLERY|NAPKIN|BEAKER|GLASSES|TUMBLER|COASTER|PLACEMAT|TRAY"),
    ("kitchen", r"KITCHEN|APRON|OVEN|TEA TOWEL|SPOON|JAM|RECIPE|EGG|SPICE|CHOPPING|SCALES|STRAW|MEASURING|PANTRY"),
    ("signs", r"\bSIGN\b|PLAQUE|KEEP CALM"),
    ("doormats", r"DOORMAT|\bMAT\b|RUG"),
    ("frames_wall", r"FRAME|PHOTO|MIRROR|CLOCK|WALL|PICTURE|CHALKBOARD|BLACKBOARD|MEMO BOARD"),
    ("storage", r"\bBOX\b|BOXES|\bTINS?\b|\bJARS?\b|DRAWER|CABINET|STORAGE|BASKET|TRINKET|CRATE|CHEST|CANISTER|HAMPER"),
    ("party", r"BUNTING|PARTY|BIRTHDAY|BALLOON|GARLAND|FLAG|CONFETTI|PARASOL|CRACKER"),
    ("stationery", r"\bCARDS?\b|PAPER|WRAP|NOTEBOOK|\bPENS?\b|PENCIL|STICKER|TAPE|CALENDAR|ENVELOPE|ERASER|RULER|NOTE|JOURNAL|BOOK"),
    ("craft_sewing", r"CRAFT|SEWING|KNITTING|\bKIT\b|RIBBON|BUTTON|LACE|DOILY|DOILIES"),
    ("toys", r"CHILDRENS|CHILDS|\bTOY|DOLL|GAME|PUZZLE|SPACEBOY|BABUSHKA|PLAYHOUSE|SKIPPING|\bBALL\b|DOMINO|JIGSAW|MAGIC|SOLDIER|TEDDY|POPCORN"),
    ("garden", r"GARDEN|UMBRELLA|WATERING|BIRD|PLANT|\bPOTS?\b|PLANTER|SEED|FEEDER|WICKER"),
    ("textiles", r"CUSHION|THROW|BLANKET|CURTAIN|QUILT|TOWEL"),
    ("jewellery", r"NECKLACE|BRACELET|EARRING|\bRING\b|HAIR|PURSE|CHARM|BROOCH|BEAD|WALLET|KEY ?RING"),
    ("bath_beauty", r"\bBATH|SOAP|PLASTER|TISSUE|TOILET|MAKE ?UP|COMPACT|SPONGE|LIP"),
    ("hooks_hardware", r"HOOK|KNOB|HANGER|\bPEG|COAT RACK|DOOR STOP|DOORSTOP"),
    ("decorations", r"HANGING|DECORATION|ORNAMENT|\bHEART|BUTTERFLY|WREATH|CHIME|DOVE|STAR\b"),
    ("vases_glass", r"VASE|GLASS|CERAMIC|ZINC|ENAMEL"),
]


def category(d):
    d = str(d).upper()
    for name, pat in RULES:
        if re.search(pat, d):
            return name
    return None


df = pd.read_csv(SRC, dtype={"Invoice": str, "StockCode": str})
n_raw = len(df)
df = df[~df.Invoice.str.startswith("C") & (df.Quantity > 0) & (df.Price > 0) & df["Customer ID"].notna()
        & df.StockCode.str.match(r"^\d")]                       # drop returns, fees, postage and manual lines
df["value"] = df.Quantity * df.Price
desc_cat = {d: category(d) for d in df.Description.dropna().unique()}
df["category"] = df.Description.map(desc_cat)
mapped_share = float(df.loc[df.category.notna(), "value"].sum() / df.value.sum())
df = df[df.category.notna()].copy()
d0 = pd.Timestamp("2009-12-01")
dt = pd.to_datetime(df.InvoiceDate)
df["month"] = (dt.dt.year - d0.year) * 12 + dt.dt.month - d0.month
df["account_id"] = df["Customer ID"].astype(int)
lines = df[["account_id", "category", "month", "value", "Country"]]

CATS = sorted(lines.category.unique()); C = len(CATS); CI = {c: i for i, c in enumerate(CATS)}
A = sorted(lines.account_id.unique()); AI = {a: i for i, a in enumerate(A)}; NA = len(A)
country = lines.groupby("account_id").Country.agg(lambda s: s.mode().iloc[0])
TOPC = country.value_counts().index[:8].tolist()
region = country.where(country.isin(TOPC), "Other").reindex(A).to_numpy()
H = 6


def mat(df_):
    M = np.zeros((NA, C))
    g = df_.groupby(["account_id", "category"]).size()
    for (a, c), _ in g.items():
        M[AI[a], CI[c]] = 1
    return M


def features(T):
    """Same purchase-history features as engine.py, for accounts active before T."""
    past = lines[lines.month < T]
    Own = mat(past)
    n_own = Own.sum(0); active = Own.sum(1) > 0
    pop = n_own / max(active.sum(), 1)
    cond = (Own.T @ Own) / np.maximum(n_own[:, None], 1)
    lift = cond / np.maximum(pop[None, :], 1e-6)
    assoc = (Own[:, :, None] * cond[None, :, :]).max(1)
    liftm = (Own[:, :, None] * lift[None, :, :]).max(1)
    nrm = np.linalg.norm(Own, axis=1, keepdims=True)
    S = (Own @ Own.T) / np.maximum(nrm @ nrm.T, 1e-9); np.fill_diagonal(S, 0)
    nb = np.argpartition(-S, 20, axis=1)[:, :20]
    w = np.take_along_axis(S, nb, 1)
    knn = (w[:, :, None] * Own[nb]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-9)
    g = past.groupby("account_id")
    spend = np.log1p(g.value.sum().reindex(A).fillna(0).to_numpy())
    lastm = g.month.max().reindex(A).fillna(-12).to_numpy(); firstm = g.month.min().reindex(A).fillna(T).to_numpy()
    nm = g.month.nunique().reindex(A).fillna(0).to_numpy()
    Y = mat(lines[(lines.month >= T) & (lines.month < T + H)])
    ii, cc = np.where((Own == 0) & active[:, None])
    return pd.DataFrame(dict(
        account_id=np.array(A)[ii], category=np.array(CATS)[cc], T=T,
        region=pd.Categorical(region[ii], categories=TOPC + ["Other"]), cat_idx=pd.Categorical(cc, categories=range(C)),
        log_spend=spend[ii], n_cats=Own.sum(1)[ii], recency=(T - lastm)[ii], tenure=(T - firstm)[ii], months_active=nm[ii],
        pop=pop[cc], assoc_max=assoc[ii, cc], lift_max=liftm[ii, cc], knn=knn[ii, cc], label=Y[ii, cc].astype(int)))


FEATS = ["region", "cat_idx", "log_spend", "n_cats", "recency", "tenure", "months_active", "pop", "assoc_max", "lift_max", "knn"]
CATF = ["region", "cat_idx"]
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=80, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, seed=7)       # identical to engine.py

# months: 0 = Dec 2009. Train on cutoffs whose 6-month outcomes end before the test cutoff; test once.
TRAIN, TEST = list(range(4, 13)), 18            # train: Apr-Dec 2010 runs (outcomes to May 2011); test: Jun 2011 run
FE = {T: features(T) for T in TRAIN + [TEST]}
X = pd.concat([FE[t] for t in TRAIN], ignore_index=True)
model = lgb.train(PARAMS, lgb.Dataset(X[FEATS], X.label, categorical_feature=CATF), num_boost_round=500)
te = FE[TEST].copy()
te["engine"] = model.predict(te[FEATS])
te["random"] = rng.random(len(te))


def topk_hit(df_, score, k=3):
    buyers = df_.groupby("account_id").label.max()
    buyers = buyers[buyers > 0].index
    d = df_[df_.account_id.isin(buyers)].sort_values(score, ascending=False).groupby("account_id").head(k)
    return float(d.groupby("account_id").label.max().mean())


res = {}
for name, col in (("Random pick", "random"), ("Most popular category", "pop"), ("Similar accounts", "knn"),
                  ("Association rules", "assoc_max"), ("Our engine", "engine")):
    top = te[col].rank(pct=True, method="first") >= 0.9
    res[name] = dict(auc=round(roc_auc_score(te.label, te[col]), 3), top1_hit=round(topk_hit(te, col, 1), 3),
                     top3_hit=round(topk_hit(te, col), 3), top10pct_lift=round(float(te.label[top].mean() / te.label.mean()), 2))
dec = te.engine.rank(pct=True) >= 0.9
out = dict(dataset="UCI Online Retail II (Chen 2012), doi 10.24432/C5CG6D",
           raw_lines=n_raw, clean_lines=int(len(lines)), accounts=NA, categories=C, products_mapped_value_share=round(mapped_share, 3),
           countries=int(country.nunique()), period="Dec 2009 - Dec 2011",
           train_runs="Apr-Dec 2010", test_run="Jun 2011, outcomes Jun-Nov 2011",
           test_pairs=int(len(te)), test_accounts=int(te.account_id.nunique()),
           test_buyers=int((te.groupby("account_id").label.max() > 0).sum()), base_rate=round(float(te.label.mean()), 4),
           top_decile_lift=round(float(te.label[dec].mean() / te.label.mean()), 2), results=res,
           not_available=["divisions", "signals", "CRM account type", "industry", "solution templates"])
print(json.dumps(out, indent=1))
json.dump(out, open(f"{O}/real_check.json", "w"), indent=1)
