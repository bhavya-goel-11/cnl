"""Product catalogue, divisions, solution templates and sales org for the
synthetic Creative Newtech dataset. Everything here is illustrative.

The six divisions follow CNL's own business lines as named in its investor presentations
(IT, gaming and high-performance computing, imaging, consumer tech and lifestyle,
surveillance and security, enterprise infrastructure). Every line is modelled as B2B:
CNL sells to resellers, sub-distributors, retail chains, online sellers, system
integrators and enterprises, never to consumers directly. Brands in comments are
examples CNL has announced; prices and quantities are assumptions."""

DIVISIONS = {
    "IT":  "IT & Computing",
    "GAM": "Gaming & HPC",
    "IMG": "Imaging & Creator",
    "LIF": "Consumer Tech & Lifestyle",
    "SEC": "Surveillance & Safety",
    "ENT": "Enterprise Infrastructure",
}

# category: (division, label, unit_price_inr, (qty_lo, qty_hi), annuity)
CATEGORIES = {
    # IT & Computing (ViewSonic, AOC, Epson, Lexar, PNY, Zion, Philips signage)
    "monitor":             ("IT", "Monitors", 11000, (5, 40), False),
    "printer":             ("IT", "Printers", 18000, (1, 8), False),
    "printer_supplies":    ("IT", "Printer supplies & ribbons", 1500, (10, 80), False),
    "memory_storage":      ("IT", "SSDs, RAM & storage", 5000, (10, 60), False),
    "laptop_essentials":   ("IT", "Docks, hubs & laptop essentials", 2500, (10, 60), False),
    "desktop_pc":          ("IT", "Desktops & mini PCs", 42000, (2, 20), False),
    "digital_signage":     ("IT", "Digital signage displays", 70000, (1, 6), False),
    "extended_warranty":   ("IT", "Extended warranty plans", 1200, (5, 60), True),
    # Gaming & HPC (Colorful, PNY, Corsair, Cooler Master, Thermaltake, CyberPowerPC)
    "gpu":                 ("GAM", "Graphics cards", 45000, (2, 20), False),
    "gaming_pc":           ("GAM", "Gaming PCs", 110000, (1, 10), False),
    "pc_components":       ("GAM", "Cases, cooling & PSUs", 7000, (5, 50), False),
    "gaming_peripherals":  ("GAM", "Gaming keyboards & mice", 6000, (5, 60), False),
    "gaming_monitor":      ("GAM", "Gaming monitors", 25000, (2, 20), False),
    "gaming_headset":      ("GAM", "Gaming headsets", 7000, (5, 40), False),
    # Imaging & Creator (Fujifilm, Instax, Olympus, GoPro, Insta360, Lexar, Cricut)
    "mirrorless_camera":   ("IMG", "Mirrorless cameras", 90000, (1, 8), False),
    "instant_camera":      ("IMG", "Instant cameras", 7000, (5, 40), False),
    "instant_film":        ("IMG", "Instant film", 800, (20, 200), False),
    "action_camera":       ("IMG", "Action & 360 cameras", 40000, (2, 15), False),
    "memory_card":         ("IMG", "Memory cards", 1200, (20, 150), False),
    "crafting_machine":    ("IMG", "Cutting & crafting machines", 25000, (1, 10), False),
    # Consumer Tech & Lifestyle (WOZOYO, pTron, Ruark, BaByliss, smart rings, air purifiers)
    "tws_audio":           ("LIF", "Earphones & headphones", 2000, (20, 150), False),
    "speakers":            ("LIF", "Speakers & soundbars", 6000, (5, 40), False),
    "charging":            ("LIF", "Chargers, cables & power banks", 900, (30, 250), False),
    "smart_home":          ("LIF", "Smart home & air purifiers", 15000, (2, 15), False),
    "grooming":            ("LIF", "Personal care appliances", 4000, (5, 40), False),
    "wearables":           ("LIF", "Smart wearables", 20000, (2, 15), False),
    # Surveillance & Safety (Matrix, Sparsh, Infinova, Ravel, InVue retail security)
    "ip_camera":           ("SEC", "IP cameras", 3500, (8, 48), False),
    "nvr":                 ("SEC", "Network video recorders", 18000, (1, 4), False),
    "surv_hdd":            ("SEC", "Surveillance HDDs", 9000, (2, 8), False),
    "access_control":      ("SEC", "Access & attendance terminals", 22000, (1, 6), False),
    "fire_alarm":          ("SEC", "Fire & life safety panels", 45000, (1, 4), False),
    "retail_security":     ("SEC", "Retail merchandise security", 15000, (2, 20), False),
    "vms_licence":         ("SEC", "Video management licences", 2500, (8, 48), True),
    # Enterprise Infrastructure (Honeywell cabling, CyberPower UPS, networking, data centre, cybersecurity)
    "structured_cabling":  ("ENT", "Structured cabling", 40000, (1, 4), False),
    "network_switch":      ("ENT", "Network & PoE switches", 14000, (1, 6), False),
    "wifi_ap":             ("ENT", "Wi-Fi access points", 9000, (4, 30), False),
    "firewall":            ("ENT", "Firewalls", 60000, (1, 3), False),
    "ups":                 ("ENT", "UPS systems", 25000, (1, 6), False),
    "rack":                ("ENT", "Racks & enclosures", 22000, (1, 4), False),
    "server_storage":      ("ENT", "Servers & AI storage", 260000, (1, 2), False),
    "cyber_subscription":  ("ENT", "Cybersecurity subscriptions", 1500, (10, 150), True),
    "managed_network":     ("ENT", "Managed network monitoring", 90000, (1, 2), True),
    "amc":                 ("ENT", "AMC / support contracts", 50000, (1, 3), True),
}

# Solution templates: cross-division bundles CNL could sell as one solution.
SOLUTIONS = {
    "GAMEZONE": ("Gaming Cafe & Esports Zone",
                 ["gaming_pc", "gpu", "gaming_monitor", "gaming_peripherals", "gaming_headset", "network_switch", "ups", "extended_warranty"]),
    "CREATOR": ("Creator Studio Kit",
                ["mirrorless_camera", "action_camera", "memory_card", "memory_storage", "monitor", "gpu"]),
    "SURV": ("Smart Surveillance Site",
             ["ip_camera", "nvr", "surv_hdd", "network_switch", "ups", "vms_licence", "amc"]),
    "STORE": ("Retail Store Fit-out",
              ["ip_camera", "retail_security", "digital_signage", "printer", "wifi_ap", "network_switch", "ups"]),
    "OFFICE": ("Smart Office Setup",
               ["monitor", "laptop_essentials", "printer", "wifi_ap", "structured_cabling", "cyber_subscription", "extended_warranty"]),
    "DATAROOM": ("Edge Data Room",
                 ["server_storage", "structured_cabling", "network_switch", "rack", "ups", "firewall", "access_control", "amc"]),
    "SAFETY": ("Fire, Safety & Access",
               ["fire_alarm", "access_control", "ip_camera", "nvr", "amc"]),
    "SHELF": ("Accessories Shelf Programme",
              ["charging", "tws_audio", "memory_card", "laptop_essentials", "wearables", "speakers"]),
}

VERTICALS = ["Education", "Retail", "BFSI", "Manufacturing", "Healthcare",
             "Government", "Hospitality", "IT/ITeS", "Media & Entertainment"]

# vertical -> relative affinity for each solution
VERTICAL_AFFINITY = {
    "Education":     {"OFFICE": 3, "SURV": 2, "SAFETY": 2, "CREATOR": 1, "DATAROOM": 1, "STORE": 0.2, "GAMEZONE": 0.5, "SHELF": 0.2},
    "Retail":        {"SHELF": 5, "STORE": 5, "SURV": 2, "SAFETY": 1, "OFFICE": 0.5, "DATAROOM": 0.5, "GAMEZONE": 0.5, "CREATOR": 0.3},
    "BFSI":          {"OFFICE": 5, "SURV": 3, "SAFETY": 3, "DATAROOM": 3, "STORE": 0.3, "SHELF": 0.1, "GAMEZONE": 0.1, "CREATOR": 0.1},
    "Manufacturing": {"SAFETY": 5, "SURV": 4, "DATAROOM": 2, "OFFICE": 2, "STORE": 0.2, "SHELF": 0.1, "GAMEZONE": 0.1, "CREATOR": 0.2},
    "Healthcare":    {"SAFETY": 4, "SURV": 3, "OFFICE": 2, "DATAROOM": 2, "STORE": 0.3, "SHELF": 0.2, "GAMEZONE": 0.1, "CREATOR": 0.2},
    "Government":    {"SURV": 5, "SAFETY": 3, "DATAROOM": 3, "OFFICE": 2, "STORE": 0.2, "SHELF": 0.1, "GAMEZONE": 0.2, "CREATOR": 0.3},
    "Hospitality":   {"SAFETY": 3, "SURV": 3, "STORE": 2, "OFFICE": 1, "GAMEZONE": 1, "SHELF": 1, "DATAROOM": 0.5, "CREATOR": 0.5},
    "IT/ITeS":       {"OFFICE": 5, "DATAROOM": 4, "SAFETY": 2, "SURV": 1, "GAMEZONE": 0.5, "CREATOR": 0.5, "STORE": 0.1, "SHELF": 0.1},
    "Media & Entertainment": {"GAMEZONE": 5, "CREATOR": 5, "STORE": 1, "SHELF": 1, "OFFICE": 1, "SURV": 0.5, "DATAROOM": 1, "SAFETY": 0.5},
}

# city: (state_code, region)
CITIES = {
    "Mumbai": ("27", "West"), "Pune": ("27", "West"), "Ahmedabad": ("24", "West"),
    "Indore": ("23", "West"), "Delhi": ("07", "North"), "Gurugram": ("06", "North"),
    "Noida": ("09", "North"), "Jaipur": ("08", "North"), "Lucknow": ("09", "North"),
    "Chandigarh": ("04", "North"), "Bengaluru": ("29", "South"), "Chennai": ("33", "South"),
    "Hyderabad": ("36", "South"), "Kochi": ("32", "South"), "Kolkata": ("19", "East"),
    "Bhubaneswar": ("21", "East"), "Guwahati": ("18", "East"), "Patna": ("10", "East"),
}
REGIONS = ["North", "West", "South", "East"]

# Fictional sales org: one rep per division per region, plus KAMs and heads.
REP_FIRST = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Ananya", "Ishaan", "Kavya",
             "Arjun", "Neha", "Vikram", "Pooja", "Siddharth", "Ritika", "Aditya", "Sneha",
             "Karan", "Tanvi", "Nikhil", "Isha", "Manav", "Shreya", "Dev", "Priya"]
REP_LAST = ["Mehta", "Iyer", "Rao", "Kapoor", "Nair", "Joshi", "Das", "Reddy",
            "Shah", "Bose", "Malhotra", "Pillai", "Kulkarni", "Sen", "Verma", "Menon",
            "Gupta", "Desai", "Chatterjee", "Saxena", "Patil", "Mishra", "Banerjee", "Khanna"]


FIRST2 = ["Rahul", "Anjali", "Sameer", "Nisha", "Yash", "Bhavna", "Gautam", "Rekha", "Harsh", "Swati", "Mohit", "Komal",
          "Amit", "Divya", "Rajat", "Pallavi", "Varun", "Simran", "Kunal", "Aarti", "Tarun", "Megha", "Abhishek", "Juhi"]
LAST2 = ["Agarwal", "Bhat", "Chopra", "Dutta", "Fernandes", "Goyal", "Hegde", "Jain", "Kamath", "Luthra", "Mathur", "Naidu",
         "Ojha", "Pandey", "Qazi", "Rathore", "Sinha", "Tiwari", "Uppal", "Vohra", "Wadhwa", "Yadav", "Zaveri", "Arora"]


def build_sales_org():
    """Two reps per division per region, two KAMs per region, six division heads, a sales head, inside sales."""
    reps = []
    i = 0
    for d in DIVISIONS:
        for r in REGIONS:
            for k, (fn, ln) in enumerate([(REP_FIRST[i], REP_LAST[i]), (FIRST2[i], LAST2[i])]):
                reps.append({"rep_id": f"R{len(reps) + 1:02d}", "name": f"{fn} {ln}", "role": "Division rep",
                             "division": d, "region": r, "slot": k})
            i += 1
    kams = [("Farhan Qureshi", "North"), ("Ritu Sehgal", "North"), ("Lakshmi Subramanian", "South"), ("Arvind Menon", "South"),
            ("Gaurav Thakkar", "West"), ("Sonal Parekh", "West"), ("Moumita Ghosh", "East"), ("Debashish Roy", "East")]
    for k, (n, r) in enumerate(kams):
        reps.append({"rep_id": f"K{k + 1:02d}", "name": n, "role": "Key account manager", "division": "ALL", "region": r, "slot": k % 2})
    heads = [("H-IT", "Prakash Hegde"), ("H-GAM", "Sunita Arora"), ("H-IMG", "Nandini Rao"),
             ("H-LIF", "Deepa Krishnan"), ("H-SEC", "Rajesh Kamat"), ("H-ENT", "Imran Sheikh")]
    for (hid, n), d in zip(heads, DIVISIONS):
        reps.append({"rep_id": hid, "name": n, "role": "Division head", "division": d, "region": "ALL", "slot": 0})
    for k, (n, r) in enumerate([("Ananth Krishnan", "South"), ("Meenal Kulkarni", "West"), ("Saurabh Tyagi", "North"), ("Rupa Sengupta", "East")]):
        reps.append({"rep_id": f"SA{k + 1}", "name": n, "role": "Solution architect", "division": "ALL", "region": r, "slot": 0})
    reps.append({"rep_id": "SH", "name": "Vivek Bhandari", "role": "Sales head", "division": "ALL", "region": "ALL", "slot": 0})
    reps.append({"rep_id": "IS", "name": "Inside sales pool", "role": "Inside sales", "division": "ALL", "region": "ALL", "slot": 0})
    return reps


# ---------------------------------------------------------------- product relationships (engineering rules a solutions team maintains)
# anchor -> {component: units per anchor unit}. Used to size proposals (bill of materials).
RATIOS = {
    "ip_camera": {"nvr": 1 / 16, "surv_hdd": 1 / 4, "network_switch": 1 / 8, "vms_licence": 1.0, "ups": 1 / 16, "amc": 1 / 32,
                  "retail_security": 1 / 4, "digital_signage": 1 / 16, "wifi_ap": 1 / 8, "printer": 1 / 16},
    "gaming_pc": {"gaming_monitor": 1.0, "gaming_peripherals": 1.0, "gaming_headset": 1.0, "gpu": 0.5, "network_switch": 1 / 12, "ups": 1 / 4},
    "gpu": {"pc_components": 1.0, "gaming_monitor": 0.5, "memory_storage": 1.0},
    "mirrorless_camera": {"memory_card": 3.0, "action_camera": 0.5, "memory_storage": 2.0, "monitor": 0.5, "gpu": 0.25},
    "monitor": {"laptop_essentials": 1.0, "printer": 1 / 15, "wifi_ap": 1 / 10, "cyber_subscription": 1.0, "extended_warranty": 1.0,
                "structured_cabling": 1 / 40},
    "server_storage": {"structured_cabling": 1.0, "network_switch": 2.0, "rack": 0.5, "ups": 1.0, "firewall": 0.5, "amc": 1.0},
    "fire_alarm": {"access_control": 1.0, "ip_camera": 8.0, "nvr": 0.5, "amc": 0.5},
    "charging": {"tws_audio": 0.4, "memory_card": 0.3, "laptop_essentials": 0.15, "wearables": 0.03, "speakers": 0.08},
    "instant_camera": {"instant_film": 6.0, "printer": 1 / 20, "speakers": 0.2},
    "network_switch": {"wifi_ap": 3.0, "structured_cabling": 0.5, "ups": 0.5, "managed_network": 0.2},
    "desktop_pc": {"monitor": 1.0, "cyber_subscription": 1.0, "printer": 1 / 10, "network_switch": 1 / 12, "ups": 1 / 6},
}

# upgrade paths: owning the first makes the second an upgrade (upsell), not a new line
UPGRADES = {"desktop_pc": "gaming_pc", "monitor": "gaming_monitor", "instant_camera": "mirrorless_camera",
            "nvr": "server_storage", "tws_audio": "speakers", "pc_components": "gpu"}

# refresh cycle in months for installed-base hardware
REFRESH_MONTHS = {"monitor": 48, "printer": 48, "desktop_pc": 48, "gaming_pc": 30, "gpu": 30, "ip_camera": 48, "nvr": 48,
                  "ups": 36, "wifi_ap": 48, "firewall": 48, "network_switch": 60, "server_storage": 60, "surv_hdd": 36,
                  "mirrorless_camera": 48}

# recurring add-ons that attach to a hardware purchase
ATTACH = {"ip_camera": ["vms_licence", "amc"], "nvr": ["amc", "vms_licence"], "server_storage": ["amc", "managed_network"],
          "firewall": ["cyber_subscription", "amc"], "desktop_pc": ["cyber_subscription", "extended_warranty"],
          "monitor": ["extended_warranty"], "printer": ["extended_warranty"], "gaming_pc": ["extended_warranty"],
          "network_switch": ["managed_network"], "wifi_ap": ["managed_network"], "fire_alarm": ["amc"],
          "access_control": ["amc"], "digital_signage": ["amc", "extended_warranty"]}

# gross-margin ASSUMPTIONS by division (for ranking only; CNL's real margins replace these)
MARGIN = {"IT": 0.05, "GAM": 0.06, "IMG": 0.08, "LIF": 0.14, "SEC": 0.11, "ENT": 0.09}
SERVICE_MARGIN = {"amc": 0.35, "managed_network": 0.35, "cyber_subscription": 0.22, "vms_licence": 0.22, "extended_warranty": 0.30}


def margin_of(cat):
    return SERVICE_MARGIN.get(cat, MARGIN[CATEGORIES[cat][0]])


# What the engine is GIVEN for sizing: rules of thumb a product manager would write down.
# They are deliberately off from the test world's true ratios (RATIOS, which only the generator uses)
# by a random factor of up to about 2x, so the sizing test is not circular. The engine corrects them
# from CNL's own invoices (opportunities.learn_ratios).
def _rules_of_thumb(seed=7, sigma=0.5):
    import numpy as _np
    r = _np.random.default_rng(seed)
    return {a: {c: float(v * _np.exp(_np.clip(r.normal(0, sigma), -0.8, 0.8))) for c, v in d.items()} for a, d in RATIOS.items()}


RULES_OF_THUMB = _rules_of_thumb()
