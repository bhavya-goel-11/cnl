"""Product catalogue, divisions, solution templates and sales org for the
synthetic Creative Newtech dataset. Everything here is illustrative."""

DIVISIONS = {
    "SEC": "Surveillance & Security",
    "NET": "Networking & Connectivity",
    "CMP": "Computing & Storage",
    "AVD": "Display & AV",
    "PWR": "Power & Infrastructure",
    "SWS": "Software & Services",
}

# category: (division, label, unit_price_inr, (qty_lo, qty_hi), annuity)
CATEGORIES = {
    "ip_camera":          ("SEC", "IP cameras", 3500, (8, 48), False),
    "nvr":                ("SEC", "Network video recorders", 18000, (1, 4), False),
    "ai_camera":          ("SEC", "AI analytics cameras", 14000, (4, 24), False),
    "access_control":     ("SEC", "Access controllers", 22000, (1, 6), False),
    "biometric_terminal": ("SEC", "Biometric terminals", 12000, (2, 10), False),
    "poe_switch":         ("NET", "PoE switches", 14000, (1, 6), False),
    "core_switch":        ("NET", "Core / L3 switches", 85000, (1, 2), False),
    "wifi_ap":            ("NET", "Wi-Fi access points", 9000, (4, 30), False),
    "firewall":           ("NET", "Routers & firewalls", 60000, (1, 3), False),
    "fiber_cabling":      ("NET", "Fibre & structured cabling", 40000, (1, 4), False),
    "laptop":             ("CMP", "Laptops", 52000, (5, 40), False),
    "desktop":            ("CMP", "Desktops", 42000, (5, 30), False),
    "mini_pc":            ("CMP", "Mini PCs", 30000, (2, 16), False),
    "monitor":            ("CMP", "Monitors", 11000, (5, 40), False),
    "surv_hdd":           ("CMP", "Surveillance HDDs", 9000, (2, 8), False),
    "nas_storage":        ("CMP", "NAS storage", 70000, (1, 2), False),
    "server":             ("CMP", "Servers", 260000, (1, 2), False),
    "printer":            ("CMP", "Printers", 18000, (1, 8), False),
    "interactive_panel":  ("AVD", "Interactive flat panels", 140000, (1, 10), False),
    "commercial_display": ("AVD", "Commercial displays", 70000, (1, 6), False),
    "projector":          ("AVD", "Projectors", 45000, (1, 6), False),
    "vc_camera":          ("AVD", "Video-conference cameras", 55000, (1, 6), False),
    "speakerphone":       ("AVD", "Conference speakerphones", 18000, (1, 6), False),
    "ups":                ("PWR", "UPS systems", 25000, (1, 6), False),
    "rack":               ("PWR", "Racks & enclosures", 22000, (1, 4), False),
    "vms_licence":        ("SWS", "Video management licences", 2500, (8, 48), True),
    "endpoint_security":  ("SWS", "Endpoint security", 1500, (10, 150), True),
    "cloud_backup":       ("SWS", "Cloud backup", 40000, (1, 3), True),
    "attendance_sw":      ("SWS", "Attendance software", 30000, (1, 3), True),
    "classroom_sw":       ("SWS", "Classroom software", 6000, (1, 10), True),
    "amc":                ("SWS", "AMC / support contracts", 50000, (1, 3), True),
    "managed_monitoring": ("SWS", "Managed monitoring", 90000, (1, 2), True),
}

# Solution templates: cross-division bundles CNL could sell as one solution.
SOLUTIONS = {
    "SURV": ("Smart Surveillance Site",
             ["ip_camera", "nvr", "surv_hdd", "poe_switch", "ups", "rack", "vms_licence", "amc"]),
    "AIVA": ("AI Video Analytics Upgrade",
             ["ai_camera", "server", "nas_storage", "vms_licence", "managed_monitoring"]),
    "BRANCH": ("Secure Branch Office",
               ["firewall", "poe_switch", "wifi_ap", "laptop", "endpoint_security", "ups", "printer"]),
    "CLASS": ("Smart Classroom",
              ["interactive_panel", "mini_pc", "wifi_ap", "classroom_sw", "ups"]),
    "MEET": ("Hybrid Meeting Room",
             ["commercial_display", "vc_camera", "speakerphone", "mini_pc", "poe_switch"]),
    "ACCESS": ("Access & Attendance",
               ["access_control", "biometric_terminal", "attendance_sw", "ip_camera", "amc"]),
    "EDGE": ("Edge Data Room",
             ["server", "nas_storage", "core_switch", "rack", "ups", "cloud_backup", "amc"]),
    "CAMPUS": ("Campus Connectivity",
               ["core_switch", "poe_switch", "wifi_ap", "fiber_cabling", "firewall", "managed_monitoring"]),
}

VERTICALS = ["Education", "Retail", "BFSI", "Manufacturing", "Healthcare",
             "Government", "Hospitality", "IT/ITeS", "Logistics"]

# vertical -> relative affinity for each solution
VERTICAL_AFFINITY = {
    "Education":     {"CLASS": 5, "CAMPUS": 3, "SURV": 2, "ACCESS": 2, "MEET": 1, "BRANCH": 1, "EDGE": 1, "AIVA": 0.5},
    "Retail":        {"SURV": 4, "AIVA": 3, "BRANCH": 3, "ACCESS": 1, "MEET": 0.5, "EDGE": 1, "CAMPUS": 0.5, "CLASS": 0.1},
    "BFSI":          {"BRANCH": 5, "SURV": 3, "ACCESS": 3, "EDGE": 2, "MEET": 2, "AIVA": 1, "CAMPUS": 1, "CLASS": 0.1},
    "Manufacturing": {"SURV": 3, "ACCESS": 4, "AIVA": 2, "CAMPUS": 3, "EDGE": 2, "BRANCH": 1, "MEET": 1, "CLASS": 0.2},
    "Healthcare":    {"SURV": 3, "ACCESS": 3, "EDGE": 2, "CAMPUS": 2, "MEET": 1, "BRANCH": 1, "AIVA": 1, "CLASS": 0.3},
    "Government":    {"SURV": 5, "AIVA": 3, "CLASS": 2, "CAMPUS": 2, "ACCESS": 2, "MEET": 1, "EDGE": 1, "BRANCH": 1},
    "Hospitality":   {"SURV": 3, "CAMPUS": 3, "ACCESS": 2, "MEET": 2, "BRANCH": 1, "AIVA": 1, "EDGE": 0.5, "CLASS": 0.1},
    "IT/ITeS":       {"MEET": 5, "BRANCH": 3, "EDGE": 3, "ACCESS": 2, "CAMPUS": 2, "SURV": 1, "AIVA": 0.5, "CLASS": 0.2},
    "Logistics":     {"SURV": 4, "AIVA": 3, "ACCESS": 3, "BRANCH": 2, "CAMPUS": 1, "EDGE": 1, "MEET": 0.5, "CLASS": 0.1},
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
    heads = [("H-SEC", "Rajesh Kamat"), ("H-NET", "Sunita Arora"), ("H-CMP", "Prakash Hegde"),
             ("H-AVD", "Nandini Rao"), ("H-PWR", "Imran Sheikh"), ("H-SWS", "Deepa Krishnan")]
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
    "ip_camera": {"nvr": 1 / 16, "surv_hdd": 1 / 4, "poe_switch": 1 / 8, "vms_licence": 1.0, "ups": 1 / 16, "rack": 1 / 32, "amc": 1 / 32},
    "ai_camera": {"server": 1 / 24, "nas_storage": 1 / 24, "vms_licence": 1.0, "managed_monitoring": 1 / 24, "poe_switch": 1 / 8},
    "firewall": {"poe_switch": 2.0, "wifi_ap": 6.0, "laptop": 12.0, "endpoint_security": 12.0, "ups": 1.0, "printer": 2.0},
    "interactive_panel": {"mini_pc": 1.0, "wifi_ap": 0.5, "classroom_sw": 1.0, "ups": 0.25},
    "commercial_display": {"vc_camera": 1.0, "speakerphone": 1.0, "mini_pc": 1.0, "poe_switch": 0.5, "server": 1 / 6,
                           "nas_storage": 1 / 6, "vms_licence": 8.0, "desktop": 2.0, "ups": 0.5, "amc": 0.5},
    "access_control": {"biometric_terminal": 2.0, "attendance_sw": 0.5, "ip_camera": 4.0, "amc": 0.5},
    "server": {"nas_storage": 1.0, "core_switch": 0.5, "rack": 0.5, "ups": 1.0, "cloud_backup": 1.0, "amc": 1.0},
    "core_switch": {"poe_switch": 4.0, "wifi_ap": 12.0, "fiber_cabling": 2.0, "firewall": 1.0, "managed_monitoring": 1.0},
    "wifi_ap": {"poe_switch": 1 / 8, "core_switch": 1 / 40, "managed_monitoring": 1 / 20, "fiber_cabling": 1 / 10, "mini_pc": 0.5, "ups": 1 / 8},
    "laptop": {"endpoint_security": 1.0, "printer": 1 / 15, "monitor": 0.5},
    "desktop": {"monitor": 1.0, "endpoint_security": 1.0, "printer": 1 / 15, "access_control": 1 / 20, "wifi_ap": 1 / 10},
}

# upgrade paths: owning the first makes the second an upgrade (upsell), not a new line
UPGRADES = {"ip_camera": "ai_camera", "projector": "interactive_panel", "desktop": "mini_pc", "nvr": "server",
            "poe_switch": "core_switch", "printer": "managed_monitoring"}

# refresh cycle in months for installed-base hardware
REFRESH_MONTHS = {"laptop": 36, "desktop": 48, "monitor": 48, "printer": 48, "ip_camera": 48, "nvr": 48, "ups": 36,
                  "wifi_ap": 48, "firewall": 48, "poe_switch": 60, "server": 60, "surv_hdd": 36}

# recurring add-ons that attach to a hardware purchase
ATTACH = {"ip_camera": ["vms_licence", "amc"], "nvr": ["amc", "vms_licence"], "ai_camera": ["managed_monitoring", "vms_licence"],
          "server": ["cloud_backup", "amc"], "nas_storage": ["cloud_backup", "amc"], "laptop": ["endpoint_security"],
          "desktop": ["endpoint_security"], "wifi_ap": ["managed_monitoring"], "core_switch": ["managed_monitoring", "amc"],
          "firewall": ["managed_monitoring", "amc"], "interactive_panel": ["classroom_sw", "amc"],
          "commercial_display": ["amc"], "access_control": ["attendance_sw", "amc"], "biometric_terminal": ["attendance_sw"]}

# gross-margin ASSUMPTIONS by division (for ranking only; CNL's real margins replace these)
MARGIN = {"CMP": 0.05, "SEC": 0.11, "NET": 0.10, "AVD": 0.09, "PWR": 0.09, "SWS": 0.22}
SERVICE_MARGIN = {"amc": 0.35, "managed_monitoring": 0.35, "cloud_backup": 0.25}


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
