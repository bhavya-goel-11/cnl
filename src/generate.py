"""Synthetic, deliberately messy multi-division dataset for Creative Newtech (v2).

The world the data comes from is NOT the world the engine assumes:
  * projects follow CNL's 8 solution templates only partly (components dropped/added),
    plus 4 hidden templates the engine is never told about, plus ad-hoc bundles;
  * signals are weaker and noisier, and most carry product hints, not solution names;
  * customers have branches in several cities and states (one PAN, several GSTINs);
  * the CRM knows account type and verticals for only part of the accounts.
Scenario "aligned" reproduces the easy v1 world, as an upper bound.
Ground truth goes to truth_* files that the pipeline never reads.

Usage: python generate.py [scenario] [out_dir]
Timeline: 36 months, month 0 = Dec 2023 ... month 35 = Nov 2026; "today" = month 36.
"""
import json, random, string, sys, os
from datetime import date
import numpy as np
import pandas as pd
from catalog import (DIVISIONS, CATEGORIES, SOLUTIONS, VERTICALS, VERTICAL_AFFINITY,
                     CITIES, build_sales_org, RATIOS, REFRESH_MONTHS)

SCENARIOS = {
    #            share of projects from: known templates / hidden templates / ad-hoc
    "aligned":   dict(mix=(1.0, 0.0, 0.0), template_noise=0.0, signal_rate=0.55, noise_signals=0.8,
                      deal_reg=0.0, branch_rate=0.0, crm_known=1.0),
    "realistic": dict(mix=(0.5, 0.25, 0.25), template_noise=0.35, signal_rate=0.30, noise_signals=1.5,
                      deal_reg=0.30, branch_rate=0.25, crm_known=0.65),
    "harsh":     dict(mix=(0.3, 0.3, 0.4), template_noise=0.5, signal_rate=0.15, noise_signals=2.5,
                      deal_reg=0.15, branch_rate=0.35, crm_known=0.5),
}
SCEN = sys.argv[1] if len(sys.argv) > 1 else "realistic"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/cnl/data"
os.makedirs(OUT, exist_ok=True)
P = SCENARIOS[SCEN]
SEED = 7
rng = np.random.default_rng(SEED)
random.seed(SEED)
N_MONTHS = 36
START = date(2023, 12, 1)

# Templates that exist in the market but that CNL has NOT written down.
HIDDEN = {
    "EVENT": ("Photo Booth & Events Kit", ["instant_camera", "instant_film", "printer", "digital_signage", "speakers", "charging"]),
    "HOTEL": ("Hotel Room Tech", ["smart_home", "speakers", "digital_signage", "wifi_ap", "charging", "access_control"]),
    "WARE":  ("Warehouse Visibility", ["ip_camera", "nvr", "wifi_ap", "structured_cabling", "ups", "managed_network"]),
    "LAB":   ("Computer & Esports Lab", ["desktop_pc", "monitor", "gpu", "network_switch", "ups", "cyber_subscription"]),
}
HIDDEN_AFF = {
    "Education": {"LAB": 5, "EVENT": 0.5, "WARE": 0.2, "HOTEL": 0.2}, "Retail": {"EVENT": 2, "WARE": 3, "HOTEL": 0.3, "LAB": 0.2},
    "BFSI": {"LAB": 1, "WARE": 0.3, "EVENT": 0.2, "HOTEL": 0.1}, "Manufacturing": {"WARE": 5, "LAB": 0.5, "EVENT": 0.1, "HOTEL": 0.2},
    "Healthcare": {"WARE": 1, "LAB": 1, "HOTEL": 1, "EVENT": 0.2}, "Government": {"WARE": 2, "LAB": 3, "EVENT": 0.5, "HOTEL": 0.2},
    "Hospitality": {"HOTEL": 5, "EVENT": 3, "WARE": 0.3, "LAB": 0.2}, "IT/ITeS": {"LAB": 2, "WARE": 0.5, "EVENT": 0.5, "HOTEL": 0.2},
    "Media & Entertainment": {"EVENT": 5, "LAB": 2, "HOTEL": 0.5, "WARE": 0.2},
}
CATS = list(CATEGORIES)


def month_date(m):
    y = START.year + (START.month - 1 + m) // 12
    mo = (START.month - 1 + m) % 12 + 1
    return date(y, mo, int(rng.integers(1, 28)))


# ---------------------------------------------------------------- accounts
PREFIX = ["Shree", "Om", "Vision", "Netlink", "Sai", "Galaxy", "Pixel", "Apex", "Prime", "Unity", "Krishna",
          "Bharat", "Sunrise", "Infinity", "Orbit", "Nexa", "Trident", "Silverline", "Bluechip", "Vertex", "Zenith",
          "Pinnacle", "Eastern", "Western", "Southern", "Northern", "Lotus", "Ganesh", "Swastik", "Aditya", "Kaveri",
          "Narmada", "Everest", "Comet", "Quantum", "Spectra", "Delta", "Saffron", "Indus", "Jyoti", "Ashoka", "Mahavir",
          "Shakti", "Tirupati", "Jagdamba", "Laxmi", "Amrit", "Ganga", "Yamuna", "Godavari", "Sahyadri", "Nilgiri",
          "Arihant", "Siddhi", "Mangal", "Navkar", "Rudra", "Ekta", "Prakash", "Surya", "Chandra", "Tara", "Kiran",
          "Akash", "Pavan", "Varun", "Agni", "Vayu", "Sagar", "Himalaya", "Vindhya", "Aravali", "Kalinga", "Magadh",
          "Avanti", "Kosala", "Panchal", "Dwarka", "Mathura", "Ujjain"]
MIDDLE = ["Infotech", "Systems", "Technologies", "Solutions", "Networks", "Computers", "Securetech", "Digital",
          "Comtech", "IT Services", "Integrators", "Electronics", "Infosystems", "Datacom", "Peripherals",
          "Automation", "Telecom", "Vision Systems", "Smart Solutions", "Infra"]
ENT = ["{} Hospitals", "{} Group of Schools", "{} Finance", "{} Studios", "{} Hotels & Resorts", "{} Gaming Arena",
       "{} Industries", "{} Cooperative Bank", "{} University", "{} Pharma", "{} Software Labs", "{} Engineering Works"]
ENT_VERT = {"Hospitals": "Healthcare", "Schools": "Education", "Finance": "BFSI", "Studios": "Media & Entertainment",
            "Hotels": "Hospitality", "Gaming": "Media & Entertainment", "Industries": "Manufacturing", "Bank": "BFSI",
            "University": "Education", "Pharma": "Manufacturing", "Software": "IT/ITeS", "Engineering": "Manufacturing"}
CHAIN = ["{} Electronics Mart", "{} Digital World", "{} Mobile Hub", "{} Lifestyle Stores", "{} Gadget Galaxy", "{} Retail Ventures"]
ONLINE = ["{} Ecom", "{} Online Retail", "{} D2C Brands", "{} Marketplace Sellers", "{} QuickShop", "{} Webstore"]
TYPE_MIX = {"Reseller": 750, "System Integrator": 450, "Sub-distributor": 150, "Enterprise": 300,
            "Retail chain": 150, "Online seller": 200}


def pan():
    return "".join(random.choices(string.ascii_uppercase, k=5)) + "".join(random.choices(string.digits, k=4)) + \
        random.choice(string.ascii_uppercase)


def gstin(state, p):
    return f"{state}{p}1Z{random.choice(string.ascii_uppercase + string.digits)}"


accounts, branches, used, used_dom = [], [], set(), set()
for atype, n in TYPE_MIX.items():
    for _ in range(n):
        while True:
            if atype in ("Enterprise", "Retail chain", "Online seller"):
                pool_ = {"Enterprise": ENT, "Retail chain": CHAIN, "Online seller": ONLINE}[atype]
                name = random.choice(pool_).format(random.choice(PREFIX))
                suffix = "Trust" if "Schools" in name else random.choice(["Pvt Ltd", "Ltd", "Private Limited"])
            else:
                name = f"{random.choice(PREFIX)} {random.choice(MIDDLE)}"
                suffix = random.choice(["Pvt Ltd", "Private Limited", "LLP", "Enterprises", "Pvt Ltd"])
            full = f"{name} {suffix}"
            if full not in used:
                used.add(full)
                break
        tid = f"A{len(accounts):05d}"
        city = random.choice(list(CITIES))
        state, region = CITIES[city]
        if atype == "Enterprise":
            verts = [next((v for k, v in ENT_VERT.items() if k in name), random.choice(VERTICALS))]
        elif atype in ("Retail chain", "Online seller"):
            verts = ["Retail"] + (["Media & Entertainment"] if rng.random() < 0.3 else [])
        elif atype == "System Integrator":
            verts = list(rng.choice(VERTICALS, size=int(rng.integers(1, 4)), replace=False))
        else:
            verts = list(rng.choice(VERTICALS, size=int(rng.integers(2, 5)), replace=False))
        size = float(np.clip(rng.lognormal(0, 0.6), 0.3, 5)) * (1.8 if atype == "Sub-distributor" else 1)
        p = pan()
        base = name.lower().replace(" ", "").replace("&", "and")[:18]
        dom = base + random.choice([".com", ".in", ".co.in"])
        k = 2
        while dom in used_dom:                      # real companies don't share an email domain
            dom = f"{base}{k}.in"; k += 1
        used_dom.add(dom)
        accounts.append(dict(true_id=tid, legal_name=full, hq_city=city, region=region, type=atype,
                             verticals="|".join(verts), size=round(size, 2), pan=p, email_domain=dom))
        # branches: HQ first; some multi-site customers have 1-2 more (other cities, maybe other states)
        bl = [(city, state)]
        if atype not in ("Reseller", "Online seller") and rng.random() < P["branch_rate"] * (2 if atype == "Retail chain" else 1):
            for c in rng.choice([c for c in CITIES if c != city], size=int(rng.integers(1, 3)), replace=False):
                bl.append((str(c), CITIES[str(c)][0]))
        g_by_state = {}
        for k, (c, s) in enumerate(bl):
            g = g_by_state.setdefault(s, gstin(s, p))     # one GSTIN per state per PAN
            branches.append(dict(true_id=tid, branch=k, city=c, gstin=g, legal_name=full,
                                 phone="9" + "".join(random.choices(string.digits, k=9))))
acc = pd.DataFrame(accounts)
br = pd.DataFrame(branches)
br_of = br.groupby("true_id").branch.agg(list).to_dict()

# ---------------------------------------------------------------- purchases
HOME = {"Reseller": ["monitor", "printer", "printer_supplies", "memory_storage", "laptop_essentials", "gaming_peripherals",
                     "memory_card", "charging", "tws_audio", "ip_camera", "extended_warranty"],
        "Sub-distributor": ["memory_storage", "monitor", "pc_components", "gpu", "memory_card", "charging", "tws_audio",
                            "ip_camera", "nvr", "printer_supplies"],
        "System Integrator": ["ip_camera", "nvr", "network_switch", "ups", "structured_cabling", "access_control"],
        "Enterprise": ["monitor", "laptop_essentials", "printer", "printer_supplies", "desktop_pc", "cyber_subscription"],
        "Retail chain": ["tws_audio", "speakers", "charging", "smart_home", "grooming", "instant_camera", "action_camera",
                         "gaming_peripherals", "wearables", "extended_warranty"],
        "Online seller": ["charging", "tws_audio", "memory_card", "laptop_essentials", "wearables", "instant_film",
                          "gaming_peripherals", "grooming"]}
RATE = {"Reseller": 0.035, "Sub-distributor": 0.02, "System Integrator": 0.11, "Enterprise": 0.06,
        "Retail chain": 0.05, "Online seller": 0.02}
FREQ = {"Sub-distributor": 0.5, "Reseller": 0.33, "System Integrator": 0.2, "Enterprise": 0.12,
        "Retail chain": 0.45, "Online seller": 0.5}
lines, projects, signals = [], [], []


def add_line(a, m, c, q, source, pid=None):
    div, _, price, _, ann = CATEGORIES[c]
    b = int(rng.choice(br_of[a["true_id"]])) if rng.random() < 0.5 else 0
    lines.append(dict(true_id=a["true_id"], branch=b, division=div, category=c, month=m, qty=int(q),
                      value_inr=round(price * float(rng.uniform(0.85, 1.12)) * q), annuity=ann,
                      source=source, project_id=pid))


def pick_components(a_verts):
    """What a real project needs: a known template (perturbed), a hidden one, or ad-hoc."""
    kind = rng.choice(["known", "hidden", "adhoc"], p=P["mix"])
    if kind == "adhoc":
        k = int(rng.integers(3, 6))
        while True:
            comps = list(rng.choice(CATS, size=k, replace=False))
            if len({CATEGORIES[c][0] for c in comps}) >= 2:
                return "ADHOC", comps
    pool, aff_tab = (SOLUTIONS, VERTICAL_AFFINITY) if kind == "known" else (HIDDEN, HIDDEN_AFF)
    keys = list(pool)
    w = np.zeros(len(keys))
    for v in a_verts:
        w += np.array([aff_tab[v].get(k, 0.1) for k in keys])
    s = keys[int(rng.choice(len(keys), p=w / w.sum()))]
    comps = list(pool[s][1])
    if P["template_noise"]:
        keep = [c for k, c in enumerate(comps) if k < 2 or rng.random() > P["template_noise"] / 2]
        extra = [c for c in rng.choice(CATS, size=int(rng.integers(0, 3)), replace=False) if c not in keep] \
            if rng.random() < P["template_noise"] else []
        comps = keep + extra
    return s, comps


wallet, drift = [], {}
for a in accounts:
    verts = a["verticals"].split("|")
    if rng.random() < 0.12:                       # this account starts moving its business to a competitor
        drift[a["true_id"]] = int(rng.integers(14, 34))
    m0 = drift.get(a["true_id"], 999)
    keep_f = lambda m: 0.85 ** (m - m0) if m >= m0 else 1.0
    pool = HOME[a["type"]]
    hdivs = list(dict.fromkeys(CATEGORIES[c][0] for c in pool))
    keep = set(rng.choice(hdivs, size=min(len(hdivs), int(rng.integers(1, 3))), replace=False))
    home = [c for c in pool if CATEGORIES[c][0] in keep]
    home = list(rng.choice(home, size=min(len(home), int(rng.integers(2, 5))), replace=False))
    first_div = {}
    share = {c: float(np.clip(rng.beta(2.5, 1.8), 0.08, 1.0)) for c in home}   # CNL's share of this account's need
    for c in home:
        wallet.append(dict(true_id=a["true_id"], category=c, cnl_share=round(share[c], 3)))
    for m in range(N_MONTHS):
        for c in home:
            if rng.random() < FREQ[a["type"]] * min(1.5, a["size"] ** 0.3) * keep_f(m):
                lo, hi = CATEGORIES[c][3]
                q = max(1, int(rng.integers(lo, hi + 1) * a["size"] * (1.6 if a["type"] == "Sub-distributor" else 1)
                               * (0.5 if c in ("desktop_pc", "gaming_pc") else 1) * share[c]))
                add_line(a, m, c, q, "run_rate")
                first_div.setdefault(CATEGORIES[c][0], m)
    rate = RATE[a["type"]] * min(2.0, a["size"] ** 0.5)
    m = 0
    while m < N_MONTHS:
        if rng.random() < rate:
            sol, comps = pick_components(verts)
            scale = float(np.clip(rng.lognormal(0, 0.5), 0.4, 4)) * a["size"] ** 0.5
            pid = f"P{len(projects):05d}"
            order = comps[:2] + list(rng.permutation(comps[2:]))
            plan, t = [], m
            for k, c in enumerate(order):
                if k:
                    t += int(rng.geometric(0.45)) - 1
                plan.append((c, t))
            projects.append(dict(project_id=pid, true_id=a["true_id"], template=sol, start_month=m,
                                 scale=round(scale, 2), components=json.dumps(plan)))
            # leading signals
            if rng.random() < P["signal_rate"] and m >= 1:
                sm = max(0, m - int(rng.integers(0, 3)))
                kind = random.choice(["Tender won", "New site / branch", "RFQ on B2B portal", "Browsed solution page",
                                      "Funding / expansion news"])
                hint_sol = sol if (kind == "Browsed solution page" and sol in SOLUTIONS) else None
                hint_cats = "|".join(order[:2]) if kind == "RFQ on B2B portal" else None
                signals.append(dict(true_id=a["true_id"], month=sm, signal=kind, hint_solution=hint_sol,
                                    hint_categories=hint_cats, project_id=pid))
            if a["type"] in ("System Integrator", "Reseller", "Retail chain") and rng.random() < P["deal_reg"]:
                signals.append(dict(true_id=a["true_id"], month=m, signal="Deal registered",
                                    hint_solution=None, hint_categories="|".join(order[:3]), project_id=pid))
            anchor = order[0]
            lo0, hi0 = CATEGORIES[anchor][3]
            q_anchor = max(1, int(round((lo0 + hi0) / 2 * scale * float(rng.uniform(0.6, 1.4)))))
            for c, tm in plan:
                if tm >= N_MONTHS:
                    continue
                div = CATEGORIES[c][0]
                rel = div in first_div and first_div[div] < tm
                p_cnl = (0.42 + (0.35 if rel else 0.0) + (0.1 if c in order[:2] else 0)) * (0.5 if tm >= m0 else 1)
                if rng.random() < p_cnl:
                    lo, hi = CATEGORIES[c][3]
                    if c == anchor:
                        q = q_anchor
                    elif c in RATIOS.get(anchor, {}):
                        q = max(1, int(round(q_anchor * RATIOS[anchor][c] * float(rng.uniform(0.75, 1.25)))))
                    else:
                        q = max(1, int(round((lo + hi) / 2 * scale * float(rng.uniform(0.6, 1.4)))))
                    add_line(a, tm, c, q, "project", pid)
                    first_div.setdefault(div, tm)
            m += 2
        m += 1
    for _ in range(int(rng.poisson(P["noise_signals"]))):
        sm = int(rng.integers(0, N_MONTHS))
        kind = random.choice(["Browsed solution page", "RFQ on B2B portal", "Funding / expansion news", "Tender won"])
        signals.append(dict(true_id=a["true_id"], month=sm, signal=kind,
                            hint_solution=random.choice(list(SOLUTIONS)) if kind == "Browsed solution page" else None,
                            hint_categories="|".join(rng.choice(CATS, size=2, replace=False)) if kind == "RFQ on B2B portal" else None,
                            project_id=None))

ldf = pd.DataFrame(lines)
aidx = {a["true_id"]: a for a in accounts}
ndiv_at = {}
for tid, g in ldf.groupby("true_id"):
    ndiv_at[tid] = g.groupby("division").month.min().sort_values().to_numpy()
renew_rows = []
for yr in range(2):                                   # renewals of renewals
    ldf = pd.DataFrame(lines)
    ren = ldf[ldf.annuity & (ldf.month + 12 < N_MONTHS) & (ldf.month >= 12 * yr) & (ldf.month < 12 * (yr + 1))]
    for r in ren.itertuples():
        due = int(r.month) + 12
        divs = (ndiv_at[r.true_id] < due).sum()
        p_ren = 0.55 + 0.06 * min(divs, 4) - (0.35 if due >= drift.get(r.true_id, 999) else 0)
        ok = rng.random() < p_ren
        renew_rows.append(dict(true_id=r.true_id, category=r.category, due_month=due, renewed=ok))
        if ok:
            add_line(aidx[r.true_id], due, r.category, int(r.qty), "renewal", r.project_id)
ldf = pd.DataFrame(lines)
for r in ldf[ldf.category.isin(list(REFRESH_MONTHS)) & ldf.source.isin(["project", "run_rate"])].itertuples():
    t = int(r.month) + REFRESH_MONTHS[r.category] + int(rng.integers(-4, 5))
    m0 = drift.get(r.true_id, 999)
    if t < N_MONTHS and r.source == "project" and rng.random() < 0.5 * (0.4 if t >= m0 else 1):
        add_line(aidx[r.true_id], t, r.category, int(r.qty), "refresh", r.project_id)
ldf = pd.DataFrame(lines).sort_values(["month", "true_id"]).reset_index(drop=True)
ldf["date"] = [month_date(int(m)).isoformat() for m in ldf.month]
ldf["invoice_id"] = [f"INV{k:07d}" for k in range(len(ldf))]
# GST e-invoicing: every B2B invoice carries the buyer's GSTIN (a few small buyers unregistered)
gst_of = br.set_index(["true_id", "branch"]).gstin
ldf["buyer_gstin"] = [gst_of[(t, b)] if rng.random() > 0.03 else None for t, b in zip(ldf.true_id, ldf.branch)]

# interactions logged by each division with the accounts it sells to
inter = []
for (tid, div), g in ldf.groupby(["true_id", "division"]):
    for m in sorted(g.month.unique()):
        if rng.random() < 0.5:
            inter.append(dict(true_id=tid, division=div, month=int(m), kind=random.choice(["Call", "Visit", "Email", "Support ticket"])))
inter = pd.DataFrame(inter)

# ---------------------------------------------------------------- messy division ledgers (one record per division x branch)
ABBR = [("Private Limited", "Pvt Ltd"), ("Pvt Ltd", "Pvt. Ltd."), ("Technologies", "Tech"), ("Solutions", "Soln"),
        ("Infotech", "Info Tech"), ("&", "and"), ("Systems", "Sys")]


def variant(name, city):
    n = name
    for a_, b_ in ABBR:
        if a_ in n and rng.random() < 0.35:
            n = n.replace(a_, b_)
    r = rng.random()
    n = n.upper() if r < 0.15 else n.lower() if r < 0.25 else n
    if rng.random() < 0.15:
        i = int(rng.integers(1, len(n) - 1))
        n = n[:i] + n[i + 1] + n[i] + n[i + 2:]
    if rng.random() < 0.12:
        n = f"{n} ({city})"
    if rng.random() < 0.08:
        n = n.replace(" Pvt Ltd", "").replace(" Private Limited", "").replace(" LLP", "")
    return n.strip()


ledger, xref = [], {}
brk = br.set_index(["true_id", "branch"])
for div in DIVISIONS:
    keys = ldf[ldf.division == div][["true_id", "branch"]].drop_duplicates().sort_values(["true_id", "branch"])
    for k, (tid, b) in enumerate(keys.itertuples(index=False)):
        r = brk.loc[(tid, b)]
        cid = f"{div}-{10000 + k * 7 + int(rng.integers(0, 6))}"
        xref[(div, tid, b)] = cid
        ledger.append(dict(division=div, div_customer_id=cid, customer_name=variant(r.legal_name, r.city),
                           city=r.city if rng.random() > 0.05 else r.city.upper(),
                           gstin=r.gstin if rng.random() > 0.3 else None,
                           email=(f"{random.choice(['purchase', 'accounts', 'info', 'sales', 'admin'])}@{aidx[tid]['email_domain']}"
                                  if rng.random() > 0.25 else None),
                           phone=r.phone if rng.random() > 0.4 else None, true_id=tid, branch=b))
led = pd.DataFrame(ledger)
ldf["div_customer_id"] = [xref[(d, t, b)] for d, t, b in zip(ldf.division, ldf.true_id, ldf.branch)]
first_rec = {}
for (d, t, b), v in sorted(xref.items()):
    first_rec.setdefault((d, t), v)
inter["div_customer_id"] = [first_rec[(d, t)] for d, t in zip(inter.division, inter.true_id)]

# ---------------------------------------------------------------- CRM: type and verticals known for only part of the accounts
hq = br[br.branch == 0].set_index("true_id")
crm = acc[rng.random(len(acc)) < P["crm_known"]][["true_id", "type", "verticals"]].copy()
crm["gstin"] = crm.true_id.map(hq.gstin)

# signals arrive keyed by the portal login's GSTIN (HQ) or, for news/tenders, only a company name
sig = pd.DataFrame(signals)
sig["date"] = [month_date(int(m)).isoformat() for m in sig.month]
sig["gstin"] = sig.true_id.map(hq.gstin)
sig["portal_company_name"] = sig.true_id.map(acc.set_index("true_id").legal_name)

# ---------------------------------------------------------------- write
acc.to_csv(f"{OUT}/truth_accounts.csv", index=False)
br.to_csv(f"{OUT}/truth_branches.csv", index=False)
pd.DataFrame(projects).to_csv(f"{OUT}/truth_projects.csv", index=False)
pd.DataFrame(wallet).to_csv(f"{OUT}/truth_wallet.csv", index=False)
pd.DataFrame([dict(true_id=k, drift_start=v) for k, v in drift.items()]).to_csv(f"{OUT}/truth_drift.csv", index=False)
pd.DataFrame(renew_rows).to_csv(f"{OUT}/truth_renewals.csv", index=False)
led[["division", "div_customer_id", "true_id", "branch"]].to_csv(f"{OUT}/truth_ledger_map.csv", index=False)
led.drop(columns=["true_id", "branch"]).to_csv(f"{OUT}/division_customer_ledgers.csv", index=False)
ldf.to_csv(f"{OUT}/truth_invoice_lines.csv", index=False)
ldf.drop(columns=["true_id", "branch", "project_id", "source"]).to_csv(f"{OUT}/invoice_lines.csv", index=False)
sig.to_csv(f"{OUT}/truth_signals.csv", index=False)
sig[["date", "month", "gstin", "portal_company_name", "signal", "hint_solution", "hint_categories"]].to_csv(f"{OUT}/signals.csv", index=False)
inter.drop(columns="true_id").to_csv(f"{OUT}/interactions.csv", index=False)
crm.drop(columns="true_id").to_csv(f"{OUT}/crm_accounts.csv", index=False)
pd.DataFrame(build_sales_org()).to_csv(f"{OUT}/sales_org.csv", index=False)
json.dump(dict(scenario=SCEN, **P, hidden_templates={k: v[0] for k, v in HIDDEN.items()}),
          open(f"{OUT}/scenario.json", "w"), indent=1)
json.dump({k: v[1] for k, v in HIDDEN.items()}, open(f"{OUT}/truth_hidden_templates.json", "w"))

print(f"[{SCEN}] accounts {len(acc)} | branches {len(br)} | lines {len(ldf)} | projects {len(projects)} "
      f"| signals {len(sig)} | ledger rows {len(led)} | crm rows {len(crm)}")
print(pd.DataFrame(projects).template.map(lambda t: "known" if t in SOLUTIONS else "adhoc" if t == "ADHOC" else "hidden").value_counts().to_dict())
print((ldf.groupby("division").value_inr.sum() / ldf.value_inr.sum()).round(3).to_dict())
