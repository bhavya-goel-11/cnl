# CNL Opportunity Engine

Creative Newtech × E-Cell IIT Bombay, Problem statement 1: grow wallet share and move from product to solution selling.

Everything runs end to end on synthetic data. The test world is built to **disagree** with the engine: half the
projects don't follow CNL's solution templates (a quarter follow 4 hidden templates, a quarter are ad-hoc), signals are
rare and noisy, customers have branches in several states, and the CRM is missing fields for about a third of companies.

v3 adds: upsell, wallet-share and retention opportunities; recurring add-ons and renewal risk; SHAP reason codes;
draft proposals with sized quantities; ranking by expected gross margin; solution-architect and direct-vs-partner
routing; a regulatory section (GST e-invoicing, DPDP); and pilot guardrails.

The three caveats of a synthetic study are tested head-on:
- **Real data**: the same model runs on real B2B invoices (UCI Online Retail II, a UK wholesaler) – `real_check.py`.
- **No circular sizing**: proposal quantities are learned from invoices; the engine is never given the test world's ratios.
- **Assumptions**: margins and costs come from published figures, and every assumed rate is stress-tested – `sensitivity.py`.

## Run it

```bash
pip install pandas numpy scikit-learn lightgbm rapidfuzz scipy
cd src
python generate.py realistic ../data      # or: aligned | harsh
python unify.py ../data                   # 1. records -> accounts (PAN, e-invoice GSTIN, fuzzy name + contacts); CRM imputation
python engine.py ../data ../out           # 2. features, LightGBM, validation/test split, walk-forward, learned templates (~5 min)
python upsell.py ../data ../out           # 2. wallet gap, retention drift, renewal risk, refresh, add-ons, upgrades
python opportunities.py ../data ../out    # 2b/3. thresholds + calibration on validation, test report, SHAP reasons,
                                          #       proposals, margin ranking, routing, digests, CRM export
python pilot.py ../data ../out            # 5. pilot power analysis, guardrails, break-even (costs from published prices)
python sensitivity.py ../out              # does the field list survive wrong margins / rates?
python real_check.py retail.csv ../out    # real-data check; retail.csv = both sheets of the UCI workbook (link below)
python export.py                          # prototype data in ../site and headline stats
./run_scenario.sh aligned; ./run_scenario.sh harsh   # robustness worlds (optional)
python verify_deck.py                     # (from repo root) flags any slide number no output explains
```

Live prototype: https://bhavya-goel-11.github.io/cnl/ (deployed from `site/` by `.github/workflows/pages.yml` on every push to `main`). To run it offline, serve `site/` with `python -m http.server`.

## Honest split of the data

| Window | Months | Used for |
|---|---|---|
| Training | cutoffs Jul 2024 – Dec 2025 | fitting models |
| Validation | Dec 2025 run, outcomes to May 2026 | choosing the template variant, tuning thresholds, calibrating |
| Test | Jun 2026 run, outcomes Jun–Nov 2026 | every reported number, never used for tuning |
| Live | today (28 Nov 2026) | the prototype's opportunities |

Files starting `truth_` hold ground truth; the pipeline never reads them (only the evaluation does).

## The six divisions

The synthetic world uses CNL's own business lines, as named in its investor presentations, and treats every line as B2B
(CNL sells to resellers, sub-distributors, retail chains, online sellers, system integrators and enterprises):

| Code | Division | Example products (brands CNL has announced) |
|---|---|---|
| IT | IT & Computing | Monitors, printers & supplies, SSDs/RAM, docks, desktops, signage (ViewSonic, AOC, Epson, Lexar, PNY) |
| GAM | Gaming & HPC | Graphics cards, gaming PCs, cases/cooling/PSUs, peripherals (Colorful, PNY, Corsair, Cooler Master, CyberPowerPC) |
| IMG | Imaging & Creator | Mirrorless, instant and action cameras, film, memory cards, crafting machines (Fujifilm, Instax, GoPro, Insta360, Cricut) |
| LIF | Consumer Tech & Lifestyle | Audio, charging, smart home, personal care, wearables (WOZOYO, pTron, BaByliss) |
| SEC | Surveillance & Safety | IP cameras, NVRs, access control, fire & life safety, retail security (Matrix, Sparsh, Infinova, Ravel) |
| ENT | Enterprise Infrastructure | Structured cabling, networking, UPS, servers, cybersecurity, AMC (Honeywell, CyberPower) |

Recurring revenue comes from AMC, extended warranty, cybersecurity subscriptions, managed network monitoring and VMS licences.
Prices, quantities and margins are assumptions.

## Key results (realistic world, test window)

- Unification: 6,642 records → 2,204 accounts; pair precision 99.0%, recall 93.7%; 99.4% of invoice value on the right account; 74% of multi-site customers kept whole
- Cross-sell: AUC 0.80 (best simple rule 0.75); 49% top-3 hit vs 43% for association rules; AUC 0.78–0.80 across 7 monthly retrains
- Solutions: 36% bought within 6 months vs 17% for a random solution
- Wallet gap: flagged pairs truly under-served 49% of the time vs 22%
- Retention: top 10% of drift scores catch 34% of truly drifting accounts (chance 10%)
- Renewal risk: riskiest fifth lapse 24% of the time vs 15% overall
- Robustness: see `out_aligned/` and `out_harsh/`
- Proposal sizing: quantities learned from first purchases are within 25% median error (rules of thumb given to the engine: 33%; typical order: 33%; the test world's hidden true ratios: 28%)
- Real data (UCI Online Retail II, 5,832 business customers, 24 product categories, test Jun–Nov 2011): AUC 0.70 vs 0.65 for the best simple rule; top 10% of scores buy at 2.5× the base rate (best rule 2.2×); top-3 hit 80% vs 79%; top-1 hit 51% vs 52% for association rules
- Assumptions: redrawing every margin and rate across wide ranges keeps a median 95% of the field list (5th percentile 92%); assumed margins blend to 8.6%, inside CNL's reported 6.9–9.6% gross margin (StockAnalysis, last six fiscal years)
- Pilot: primary metric = flagged products bought within 90 days (12.3% baseline); ~5,500 active accounts (about 600 receiving opportunities) for 80% power on a 25% relative lift; revenue as the primary metric would need ~7,400
- Pilot cost from published salaries and AWS prices: ₹5.5–12.5 L for 6 months; break-even ₹1.4–3.3 Cr of incremental revenue at CNL's FY26 EBITDA margin of 3.83%

## What is still assumed

The CNL world is synthetic (the real-data check covers the core model only: the retail log has no divisions,
signals or CRM). The GST registry lookup is simulated; industries can't be inferred from purchases (left unknown);
partners' end customers are invisible except via deal registrations/RFQs; demo activity after creation is simulated.
Relative margins between divisions, gap-recovery, save and refresh rates remain estimates until the pilot measures
them – the sensitivity check shows the field list barely moves if they are wrong. Refresh can't be tested on 36 months.

## Data and sources

- Real-data check: Chen, D. (2012). Online Retail II. UCI Machine Learning Repository, https://doi.org/10.24432/C5CG6D (CC BY 4.0). Not included; download and export both sheets to `retail.csv`.
- CNL business lines: CNL investor presentations Q1 FY26, Q2 FY26 and Q1 FY27 (creativenewtech.com, NSE filings).
- CNL FY26 results: total income ₹2,717.51 Cr, EBITDA ₹104.00 Cr (3.83%) – CNL media release, May 2026.
- Salaries: Indeed India (data analyst), Payscale India (inside sales). Cloud: AWS Mumbai prices via DoiT and Bytebase. USD/INR 95 (Wise).
- GST e-invoicing: CBIC notifications; DPDP Act 2023 and DPDP Rules 2025.
