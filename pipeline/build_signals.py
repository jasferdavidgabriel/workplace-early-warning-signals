"""
Build the dashboard dataset (data/signals.csv) from Statistics Canada tables.

Every row follows the Common Data Schema from the Intupact data room index:
source_id, observation_date, country, province_state, industry_naics, industry_code,
architecture_layer, construct, subgroup, raw_variable, raw_value, standardized_value,
unit, notes.

USAGE (run from the capstone-dashboard folder)

  1. Full build. Put any StatCan CSVs you already have in a folder called raw/
     (for example 14100054.csv, 14100196.csv, 14100027.csv, 14100125.csv).
     Missing tables are downloaded automatically from Statistics Canada:

        python3 pipeline/build_signals.py --download

     Add --skip-big to skip the 1 GB job leavers table (14100125).

  2. Quick build from the summary outputs you already made:

        python3 pipeline/build_signals.py --from-outputs lfs_summary_output.csv lfs_extra_output.csv

Raw files are never modified. Every transformation is listed in TABLES below.
"""

import argparse
import io
import os
import re
import sys
import urllib.request
import zipfile

import pandas as pd

YEARS = [str(y) for y in range(2017, 2026)]
META = {"REF_DATE", "GEO", "DGUID", "UOM", "UOM_ID", "SCALAR_FACTOR", "SCALAR_ID", "VECTOR",
        "COORDINATE", "VALUE", "STATUS", "SYMBOL", "TERMINATED", "DECIMALS"}
TOTAL_WORDS = ("Total", "Both sexes", "15 years and over")
PROVINCES = ["Canada", "Newfoundland and Labrador", "Prince Edward Island", "Nova Scotia",
             "New Brunswick", "Quebec", "Ontario", "Manitoba", "Saskatchewan", "Alberta",
             "British Columbia"]

# Harmonized industry groups: the 16 LFS industry groups. Each NAICS code found in a
# table label is mapped to one group. Codes marked APPROX only partly overlap.
CODE2GROUP = {
    "111-112": "Agriculture", "11": "Agriculture",
    "21": "Natural resources",
    "22": "Utilities", "23": "Construction", "31-33": "Manufacturing",
    "41": "Wholesale and retail trade", "44-45": "Wholesale and retail trade",
    "48-49": "Transportation and warehousing",
    "51": "Information, culture and recreation", "71": "Information, culture and recreation",
    "52": "Finance, insurance and real estate", "53": "Finance, insurance and real estate",
    "52-53": "Finance, insurance and real estate",
    "54": "Professional, scientific and technical services",
    "55": "Business, building and other support services",
    "56": "Business, building and other support services",
    "55-56": "Business, building and other support services",
    "61": "Educational services", "62": "Health care and social assistance",
    "72": "Accommodation and food services", "81": "Other services",
    "91": "Public administration",
}
APPROX = {"11": "JVWS sector 11 includes forestry and fishing",
          "21": "JVWS sector 21 excludes forestry and fishing"}

ABSENCE_STATS = {
    "Total incidence rate": ("absence_rate", "% of full time employees absent in a week"),
    "Incidence rate, illness or disability": ("illness_absence_rate", "% of full time employees absent for illness in a week"),
    "Days lost per worker in a year, illness or disability": ("illness_days", "days per worker per year"),
    "Days lost per worker in a year, personal or family responsibility": ("family_days", "days per worker per year"),
    "Total days lost per worker in a year": ("total_days_lost", "days per worker per year"),
}

STATCAN_ZIP = "https://www150.statcan.gc.ca/n1/tbl/csv/{pid}-eng.zip"


# ---------------------------------------------------------------- helpers

def log(msg):
    print(msg, flush=True)


def find_col(cols, *keywords, required=True):
    for c in cols:
        if any(k.lower() in c.lower() for k in keywords):
            return c
    if required:
        raise KeyError(f"No column matching {keywords}. Columns are: {list(cols)}")
    return None


def get_table(pid, raw_dir, download):
    """Return the path to <pid>.csv in raw_dir, downloading it if allowed."""
    path = os.path.join(raw_dir, f"{pid}.csv")
    if os.path.exists(path):
        return path
    if not download:
        log(f"  skip {pid}: {path} not found (use --download to fetch it)")
        return None
    url = STATCAN_ZIP.format(pid=pid)
    log(f"  downloading {url}")
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Accept": "application/zip,application/octet-stream,*/*",
    })
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
    except Exception as ex:
        log(f"  could not download {pid} ({ex}).")
        log(f"  Download it by hand: open {url} in your browser, unzip it, and put {pid}.csv in {raw_dir}/")
        return None
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv") and "MetaData" not in n)
        with z.open(name) as src, open(path, "wb") as dst:
            dst.write(src.read())
    return path


def read_filtered(path, keep_fn, geos=("Canada",)):
    parts = []
    for chunk in pd.read_csv(path, chunksize=500_000, low_memory=False, dtype=str):
        chunk = chunk[chunk["GEO"].isin(geos) & chunk["REF_DATE"].str[:4].isin(YEARS)]
        if len(chunk):
            parts.append(keep_fn(chunk))
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts)
    df["VALUE"] = pd.to_numeric(df["VALUE"], errors="coerce")
    df["YEAR"] = df["REF_DATE"].str[:4]
    return df


def totals_only(df, skip):
    """Keep the 'Total' member of every dimension column not listed in skip."""
    for c in df.columns:
        if c in META or c in skip or c == "YEAR":
            continue
        mask = df[c].fillna("").str.startswith(TOTAL_WORDS)
        if mask.any():
            df = df[mask]
    return df


def parse_codes(label):
    m = re.search(r"\[(.*?)\]", str(label))
    return [c.strip() for c in m.group(1).split(",")] if m else []


# Some tables name the broad LFS groups without codes in brackets. Match those by name and
# give them the LFS code set, so they win over their sub-industries in collapse_industries.
NAME2GROUP = {
    "agriculture": ("Agriculture", "111-112, 1100, 1151-1152"),
    "forestry, fishing, mining": ("Natural resources", "21, 113-114, 1153, 2100"),
    "wholesale and retail trade": ("Wholesale and retail trade", "41, 44-45"),
    "finance, insurance, real estate": ("Finance, insurance and real estate", "52, 53"),
    "business, building and other support services": ("Business, building and other support services", "55, 56"),
    "information, culture and recreation": ("Information, culture and recreation", "51, 71"),
}
ADMIN_LEVELS = ["Federal administration", "Provincial administration", "Local and other administration"]


def industry_group(label):
    """Map a table's industry label to a harmonized group, its codes and a note."""
    text = str(label).lower()
    if text.startswith("total"):
        return "All industries", "", ""
    codes = parse_codes(label)
    for c in codes:
        if c in CODE2GROUP:
            return CODE2GROUP[c], ", ".join(codes), APPROX.get(c, "")
    if not codes:
        for start, (group, code_set) in NAME2GROUP.items():
            if text.startswith(start):
                return group, code_set, ""
    return None, "", ""


def rows(df, source_id, layer, construct, unit, raw_variable, industry=None, subgroup="",
         province=None, notes=""):
    """Turn a frame with YEAR and VALUE columns into Common Data Schema rows."""
    out = pd.DataFrame({
        "source_id": source_id,
        "observation_date": df["YEAR"].values,
        "country": "Canada",
        "province_state": (df[province].values if province else ""),
        "industry_naics": (df[industry].values if industry else ""),
        "industry_code": (df["industry_code"].values if "industry_code" in df else ""),
        "architecture_layer": layer,
        "construct": construct,
        "subgroup": (df[subgroup].values if subgroup in df.columns else subgroup),
        "raw_variable": raw_variable,
        "raw_value": df["VALUE"].values,
        "unit": unit,
        "notes": (df["note"].values if "note" in df else notes),
    })
    return out


def collapse_industries(df, ind_col):
    """Map labels to groups. When a table has both a broad label and its parts,
    keep the broad one; if only parts exist, average them (noted)."""
    mapped = df[ind_col].map(industry_group)
    df = df.assign(industry_naics=[m[0] for m in mapped],
                   industry_code=[m[1] for m in mapped],
                   note=[m[2] for m in mapped])
    df = df[df["industry_naics"].notna()].copy()
    df["n_codes"] = df["industry_code"].str.count(",") + (df["industry_code"] != "")
    keys = ["industry_naics", "YEAR"]
    best = df.groupby(keys)["n_codes"].transform("max")
    df = df[df["n_codes"] == best]
    agg = df.groupby(keys, as_index=False).agg(
        VALUE=("VALUE", "mean"), industry_code=("industry_code", "first"),
        note=("note", "first"), n=("VALUE", "size"))
    agg.loc[agg["n"] > 1, "note"] = "average of sub-industries"
    return agg


# ---------------------------------------------------------------- tables

def absence_by_industry(path):
    """14100191 Work absence of full time employees by industry, annual."""
    stat_names = ABSENCE_STATS

    def keep(c):
        s = find_col(c.columns, "Work absence statistics", "statistics")
        ind = find_col(c.columns, "NAICS", "Industry")
        c = c[c[s].isin(stat_names)]
        return totals_only(c, skip={s, ind})

    df = read_filtered(path, keep)
    if df.empty:
        return []
    s = find_col(df.columns, "Work absence statistics", "statistics")
    ind = find_col(df.columns, "NAICS", "Industry")
    out = []
    for stat, (construct, unit) in stat_names.items():
        sub = collapse_industries(df[df[s] == stat], ind)
        out.append(rows(sub, "LFS_14100191", "behaviour", construct, unit, stat, industry="industry_naics"))
        # Levels of government (federal, provincial, local) kept as subgroups of public administration
        lvl = df[(df[s] == stat) & df[ind].isin(ADMIN_LEVELS)].rename(columns={ind: "subgroup"})
        if not lvl.empty:
            lvl = lvl.assign(industry_naics="Public administration")
            out.append(rows(lvl, "LFS_14100191", "behaviour", construct, unit, stat,
                            industry="industry_naics", subgroup="subgroup"))
    return out


def tenure_by_industry(path):
    """14100054 Job tenure by industry, monthly -> annual averages.
    Canada for every industry; provinces for public administration."""
    short = ["1 to 3 months", "4 to 6 months", "7 to 12 months"]

    def keep(c):
        ten = find_col(c.columns, "Job tenure")
        ind = find_col(c.columns, "NAICS", "Industry")
        c = c[(c["GEO"] == "Canada") | c[ind].str.startswith("Public administration")]
        return totals_only(c, skip={ten, ind})

    df = read_filtered(path, keep, geos=PROVINCES)
    if df.empty:
        return []
    ten = find_col(df.columns, "Job tenure")
    ind = find_col(df.columns, "NAICS", "Industry")
    tot = df[df[ten] == "Total employed, all months"].groupby(["GEO", ind, "REF_DATE"])["VALUE"].sum()
    sh = df[df[ten].isin(short)].groupby(["GEO", ind, "REF_DATE"])["VALUE"].sum()
    monthly = pd.DataFrame({"share": sh / tot * 100, "emp": tot}).reset_index()
    monthly["YEAR"] = monthly["REF_DATE"].str[:4]
    annual = monthly.groupby(["GEO", ind, "YEAR"], as_index=False)[["share", "emp"]].mean()
    avg = (df[df[ten] == "Average tenure"].groupby(["GEO", ind, "YEAR"], as_index=False)["VALUE"].mean())
    out = []
    for measure, construct, unit, raw in [
        ("share", "short_tenure_share", "% of employees in job 12 months or less", "1 to 12 months / total employed"),
        ("emp", "employment", "thousands of employees", "Total employed, all months")]:
        a = annual.rename(columns={measure: "VALUE"})
        for geo, g in a.groupby("GEO"):
            sub = collapse_industries(g, ind)
            out.append(rows(sub.assign(GEO=geo), "LFS_14100054", "behaviour" if measure == "share" else "context",
                            construct, unit, raw, industry="industry_naics", province="GEO"))
    for geo, g in avg.groupby("GEO"):
        sub = collapse_industries(g, ind)
        out.append(rows(sub.assign(GEO=geo), "LFS_14100054", "behaviour", "avg_tenure_months",
                        "months in current job", "Average tenure", industry="industry_naics", province="GEO"))
    return out


def vacancies_by_industry(path):
    """14100400 Job vacancies and payroll employees by industry sector, quarterly (SA).
    Vacancies and payroll employees are summed into the 16 groups, then
    rate = vacancies / (vacancies + payroll employees), averaged over the year's quarters."""
    def keep(c):
        st = find_col(c.columns, "Statistics")
        ind = find_col(c.columns, "NAICS", "Industry")
        c = c[c[st].isin(["Job vacancies", "Payroll employees"])]
        return totals_only(c, skip={st, ind})

    df = read_filtered(path, keep)
    if df.empty:
        return []
    st = find_col(df.columns, "Statistics")
    ind = find_col(df.columns, "NAICS", "Industry")
    mapped = df[ind].map(industry_group)
    df = df.assign(industry_naics=[m[0] for m in mapped], industry_code=[m[1] for m in mapped],
                   note=[m[2] for m in mapped])
    df = df[df["industry_naics"].notna()]
    wide = df.pivot_table(index=["industry_naics", "REF_DATE", "YEAR"], columns=st, values="VALUE", aggfunc="sum")
    wide["VALUE"] = wide["Job vacancies"] / (wide["Job vacancies"] + wide["Payroll employees"]) * 100
    annual = wide.groupby(["industry_naics", "YEAR"], as_index=False)["VALUE"].mean()
    notes = df.groupby("industry_naics")["note"].apply(lambda s: "; ".join(sorted(set(x for x in s if x))))
    codes = df.groupby("industry_naics")["industry_code"].apply(lambda s: ", ".join(sorted(set(s))))
    annual["note"] = annual["industry_naics"].map(notes)
    annual["industry_code"] = annual["industry_naics"].map(codes)
    return [rows(annual, "JVWS_14100400", "external", "vacancy_rate",
                 "% of positions vacant", "Job vacancies / (vacancies + payroll employees)",
                 industry="industry_naics")]


def absence_by_sector(path):
    """14100196 Work absence by public and private sector, annual, by gender."""
    stats = ABSENCE_STATS

    def keep(c):
        s = find_col(c.columns, "Work absence statistics")
        return c[c[s].isin(stats)]

    df = read_filtered(path, keep)
    if df.empty:
        return []
    s = find_col(df.columns, "Work absence statistics")
    sec = find_col(df.columns, "Public and private")
    g = find_col(df.columns, "Gender", "Sex")
    df["subgroup"] = df[sec] + " | " + df[g].str.replace("Total - Gender", "All genders").str.replace("+", "", regex=False)
    out = []
    for stat, (construct, unit) in stats.items():
        sub = df[df[s] == stat]
        out.append(rows(sub, "LFS_14100196", "behaviour", construct, unit, stat, subgroup="subgroup"))
    return out


def employment_by_sector(path):
    """14100027 Employment by class of worker, annual: public vs private employees."""
    def keep(c):
        cw = find_col(c.columns, "Class of worker")
        c = c[c[cw].str.contains("Public sector|Private sector", regex=True, na=False)]
        return totals_only(c, skip={cw})

    df = read_filtered(path, keep)
    if df.empty:
        return []
    cw = find_col(df.columns, "Class of worker")
    df = df.groupby([cw, "YEAR"], as_index=False)["VALUE"].mean().rename(columns={cw: "subgroup"})
    return [rows(df, "LFS_14100027", "context", "employment", "thousands of employees",
                 "Employment by class of worker", subgroup="subgroup")]


def leavers_by_age(path):
    """14100125 Reason for leaving job (monthly): dissatisfied leavers by age, annual average."""
    ages = ["15 to 24 years", "25 to 54 years", "55 years and over"]

    def keep(c):
        r = find_col(c.columns, "Reason")
        a = find_col(c.columns, "Age group")
        c = c[c[r].isin(["Job leavers", "Dissatisfied"]) & c[a].isin(ages)]
        return totals_only(c, skip={r, a})

    df = read_filtered(path, keep)
    if df.empty:
        return []
    r = find_col(df.columns, "Reason")
    a = find_col(df.columns, "Age group")
    ann = df.groupby([a, r, "YEAR"])["VALUE"].mean().unstack(r).reset_index()
    ann["VALUE"] = ann["Dissatisfied"] / ann["Job leavers"] * 100
    ann = ann.rename(columns={a: "subgroup"})
    return [rows(ann, "LFS_14100125", "behaviour", "dissatisfied_leaver_share",
                 "% of job leavers who left because dissatisfied", "Dissatisfied / Job leavers",
                 subgroup="subgroup", notes="All industries; people not working now who left a job in the past year")]


# ---------------------------------------------------------------- PSES

PSES_MEASURES = [
    # construct, keywords that must all appear in the question text, value column, layer
    ("pses_intent_to_leave", ["leave", "position"], "answer1", "how people feel"),
    ("pses_workload", ["workload"], "positive", "workplace"),
    ("pses_recognition", ["recogni"], "positive", "workplace"),
    ("pses_work_life", ["balance"], "positive", "workplace"),
    ("pses_tools", ["tools", "equipment"], "positive", "workplace"),
]


# Question text by question number (2024 numbering, from the TBS question number concordance).
# Used when a results file has no question text column (the 2024 main file has codes only).
PSES_KNOWN_TITLES = {
    "57_1": "question 57_1. do you intend to leave your current position in the next two years?",
    "18": "question 18. i can complete my assigned workload during my regular working hours.",
    "9": "question 9. i receive meaningful recognition for work well done.",
    "7": "question 7. i have support at work to balance my work and personal life.",
    "1": "question 1. i have the tools, technology and equipment i need to do my job.",
}


def pses_code(q):
    """'D57_1' -> '57_1', 'Q09' -> '9', so codes match across files that format them differently."""
    s = "".join(ch for ch in str(q) if ch.isdigit() or ch == "_")
    return "_".join(part.lstrip("0") or "0" for part in s.split("_") if part != "")


def pses_files(raw_dir):
    """All PSES results CSVs in raw/ or raw/new_downloads (name contains 'pses', 'subset' or 'saff')."""
    found = []
    for folder in (raw_dir, os.path.join(raw_dir, "new_downloads")):
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            low = name.lower()
            if low.endswith(".csv") and any(k in low for k in ("pses", "subset", "saff", "principal")):
                found.append(os.path.join(folder, name))
    # The main file has all-respondent results, so read it first; it wins over subsets for the same year
    return sorted(found, key=lambda f: (0 if "principal" in f.lower() or "main" in os.path.basename(f).lower() else 1, f))


def pses(path, lookup):
    """Public Service Employee Survey results: department level and public service total, overall
    respondents only (no demographic breakdown). Intent to leave uses the first answer ('Yes');
    workplace measures use the most positive share. Codes such as 9999 are treated as missing."""
    head = pd.read_csv(path, nrows=5, dtype=str, encoding_errors="replace")
    cols = {c.upper(): c for c in head.columns}
    def pick(*names, required=True):
        for n in names:
            if n in cols:
                return cols[n]
        if required:
            raise KeyError(f"PSES column not found, tried {names}. Columns are: {list(head.columns)}")
        return None
    c_year = pick("SURVEYR", "SURVEY_YEAR", "YEAR")
    c_l1 = pick("LEVEL1ID")
    c_l2 = pick("LEVEL2ID")
    c_by = pick("BYCOND", required=False)
    c_name = pick("DEPT_E", "DEPARTMENT_E", "ORGANIZATION_E", "ORG_E", "DEPT_NAME_E", required=False)
    log(f"  PSES file columns: {list(head.columns)}")
    c_q = pick("QUESTION", "QUESTION_ID")
    c_title = pick("TITLE_E", "QUESTION_E", "QUESTION_TEXT_E", required=False)
    c_a1 = pick("ANSWER1")
    c_pos = pick("MOST_POSITIVE_OR_LEAST_NEGATIVE", "POSITIVE", "AGREE", required=False)
    c_n = pick("ANSCOUNT", "RESPONDENTS", "N", required=False)
    log(f"  PSES columns used: year={c_year}, dept={c_name}, question={c_q}/{c_title}, yes={c_a1}, positive={c_pos}")

    keep = [c for c in (c_year, c_l1, c_l2, c_by, c_name, c_q, c_title, c_a1, c_pos, c_n) if c]
    blank = {"", "nan", "none", "total", "0", "00", "000"}
    parts, grouped, total_rows, by_values = [], [], 0, set()
    for chunk in pd.read_csv(path, chunksize=300_000, dtype=str, usecols=keep, encoding_errors="replace"):
        total_rows += len(chunk)
        l2 = pd.to_numeric(chunk[c_l2], errors="coerce").fillna(0)
        chunk = chunk[l2 == 0]
        if c_by:
            by = chunk[c_by].fillna("").str.strip()
            by_values.update(by.unique()[:20])
            overall = by.str.lower().isin(blank)
            grouped.append(chunk[~overall])
            chunk = chunk[overall]
        parts.append(chunk)
    df = pd.concat(parts)
    method = "all respondents"
    if df.empty and grouped and c_n:
        # No 'all respondents' rows (for example Subset 4 is split by occupational level).
        # Rebuild department totals: weighted average across the groups of one breakdown variable,
        # weighted by the number of respondents in each group.
        g = pd.concat(grouped)
        g["var"] = g[c_by].str.split("=").str[0].str.strip()
        main_var = g["var"].value_counts().idxmax()
        g = g[g["var"] == main_var].copy()
        g["w"] = pd.to_numeric(g[c_n], errors="coerce")
        keys = [c_year, c_l1, c_q, c_title]
        agg = {}
        for col in [c for c in (c_a1, c_pos) if c]:
            v = pd.to_numeric(g[col], errors="coerce")
            ok = (v >= 0) & (v <= 100) & g["w"].gt(0)
            g[col + "_wv"] = (v * g["w"]).where(ok)
            g[col + "_ww"] = g["w"].where(ok)
            agg[col + "_wv"] = "sum"
            agg[col + "_ww"] = "sum"
        s = g.groupby(keys, as_index=False, dropna=False).agg(agg)
        for col in [c for c in (c_a1, c_pos) if c]:
            s[col] = (s[col + "_wv"] / s[col + "_ww"]).round(1).astype(str)
        keys = [k for k in keys if k]
        if c_name:
            names = g.drop_duplicates(c_l1).set_index(c_l1)[c_name]
            s[c_name] = s[c_l1].map(names)
        df = s[keys + ([c_name] if c_name else []) + [c for c in (c_a1, c_pos) if c]]
        method = f"rebuilt from {main_var} groups, weighted by respondents"
    log(f"  PSES rows: {total_rows:,} in file, {len(df):,} department level rows ({method})")
    if df.empty:
        log(f"  Sample {c_by} values: {sorted(by_values)[:15]}")
        return []
    df["code"] = df[c_q].map(pses_code)
    if c_title:
        df["title"] = df[c_title].fillna("").str.lower()
        # Remember question text and department names for files that only have codes
        lookup["titles"].update(df.drop_duplicates("code").set_index("code")["title"].to_dict())
        if c_name:
            lookup["depts"].update(df.drop_duplicates(c_l1).set_index(c_l1)[c_name].to_dict())
    else:
        titles = dict(PSES_KNOWN_TITLES, **lookup["titles"])
        df["title"] = df["code"].map(titles).fillna("")
        log(f"  No question text in this file: matched {df.loc[df['title'] != '', 'code'].nunique()} question codes "
            f"to text from the other PSES file or the TBS concordance")
    if not c_name and lookup["depts"]:
        c_name = "DEPT_NAME"
        df[c_name] = df[c_l1].map(lookup["depts"])
    if (df["title"].str.len() == 0).mean() > 0.9:
        log("  Question text column is mostly empty; check the TITLE_E column")
    log("  Sample questions: " + " | ".join(df.drop_duplicates(c_q)["title"].str[:60].head(6)))
    out = []
    for construct, words, valcol, layer in PSES_MEASURES:
        m = df[df["title"].apply(lambda t: all(w in t for w in words))]
        if m.empty:
            log(f"  {construct}: no question matched {words}")
            continue
        # Question numbers change between survey years, so pick the matching question in each year
        firsts = (m.dropna(subset=[c_q]).sort_values(c_q).groupby(m[c_year].str[:4]).first()[c_q])
        q = ", ".join(f"{y}:{v}" for y, v in firsts.items())
        m = m[[qq == firsts.get(str(y)[:4]) for qq, y in zip(m[c_q], m[c_year])]]
        col = c_a1 if valcol == "answer1" else (c_pos or c_a1)
        v = pd.to_numeric(m[col], errors="coerce")
        m = m.assign(VALUE=v.where((v >= 0) & (v <= 100)), YEAR=m[c_year].str[:4])
        m = m.dropna(subset=["VALUE"])
        l1n = pd.to_numeric(m[c_l1], errors="coerce").fillna(0)
        dept = pd.Series([f"Organization {int(v)}" for v in l1n], index=m.index)
        if c_name:
            dept = m[c_name].where(m[c_name].notna() & (m[c_name].astype(str).str.strip() != ""), dept)
        m["subgroup"] = ["Public service" if v == 0 else n for v, n in zip(l1n, dept)]
        ps_tot = m[m["subgroup"] == "Public service"].sort_values("YEAR")
        if not ps_tot.empty:
            log(f"    public service: " + ", ".join(f"{y} {v:.1f}%" for y, v in zip(ps_tot["YEAR"], ps_tot["VALUE"])))
        log(f"  {construct}: question {q} \"{m['title'].iloc[0][:70]}\", {len(m)} rows")
        r = rows(m, "PSES", layer, construct, "% of employees", f"{q}: {m['title'].iloc[0][:80]}",
                 subgroup="subgroup", notes=f"Public Service Employee Survey, department level, {method}")
        r["industry_naics"] = "Public administration"
        out.append(r)
    return out


TABLES = [
    ("14100191", absence_by_industry, False),
    ("14100054", tenure_by_industry, False),
    ("14100400", vacancies_by_industry, False),
    ("14100196", absence_by_sector, False),
    ("14100027", employment_by_sector, False),
    ("14100125", leavers_by_age, True),   # big file
]


# ---------------------------------------------------------------- quick mode

def from_outputs(summary_path, extra_path):
    """Convert the earlier lfs_summary_output.csv and lfs_extra_output.csv."""
    out = []
    s = pd.read_csv(summary_path)
    e = pd.read_csv(extra_path)
    absence_map = ABSENCE_STATS
    base = dict(country="Canada", province_state="", industry_naics="", industry_code="", notes="")
    for _, r in s[s["table"] == 14100196].iterrows():
        construct, unit = absence_map[r["measure"]]
        out.append(dict(base, source_id="LFS_14100196", observation_date=str(r["year"]), architecture_layer="behaviour",
                        construct=construct, subgroup=f"{r['group']} | All genders", raw_variable=r["measure"],
                        raw_value=r["value"], unit=unit))
    for _, r in s[s["table"] == 14100054].iterrows():
        ind = "All industries" if r["group"].startswith("Total") else "Public administration"
        construct, unit = (("short_tenure_share", "% of employees in job 12 months or less")
                           if r["measure"].startswith("Share") else ("avg_tenure_months", "months in current job"))
        out.append(dict(base, source_id="LFS_14100054", observation_date=str(r["year"]), province_state="Canada",
                        industry_naics=ind, architecture_layer="behaviour", construct=construct, subgroup="",
                        raw_variable=r["measure"], raw_value=r["value"], unit=unit))
    for _, r in e.iterrows():
        a, g, sub, yr, v = r["analysis"], r["group"], r.get("sub"), str(r["year"]), r["value"]
        if a.startswith("1. "):
            stat = a[3:].replace(" by sector and gender", "")
            construct, unit = absence_map[stat]
            gender = str(sub).replace("Total - Gender", "All genders").replace("+", "")
            out.append(dict(base, source_id="LFS_14100196", observation_date=yr, architecture_layer="behaviour",
                            construct=construct, subgroup=f"{g} | {gender}", raw_variable=stat, raw_value=v, unit=unit))
        elif a.startswith(("2a.", "2b.", "2c.")):
            construct, unit, layer = {
                "2a.": ("short_tenure_share", "% of employees in job 12 months or less", "behaviour"),
                "2b.": ("avg_tenure_months", "months in current job", "behaviour"),
                "2c.": ("employment", "thousands of employees", "context")}[a[:3]]
            out.append(dict(base, source_id="LFS_14100054", observation_date=yr, province_state=g,
                            industry_naics="Public administration", architecture_layer=layer, construct=construct,
                            subgroup="", raw_variable=a, raw_value=v, unit=unit))
        elif a.startswith("3b."):
            out.append(dict(base, source_id="LFS_14100125", observation_date=yr, architecture_layer="behaviour",
                            construct="dissatisfied_leaver_share", subgroup=g,
                            unit="% of job leavers who left because dissatisfied", raw_variable=a, raw_value=v,
                            notes="All industries; people not working now who left a job in the past year"))
        elif a.startswith("4a."):
            out.append(dict(base, source_id="LFS_14100027", observation_date=yr, architecture_layer="context",
                            construct="employment", subgroup=g, unit="thousands of employees",
                            raw_variable=a, raw_value=v))
    df = pd.DataFrame(out)
    # Province rows duplicate Canada-level public administration tenure; keep one copy
    return df.drop_duplicates(subset=["source_id", "observation_date", "province_state", "industry_naics",
                                      "construct", "subgroup"], keep="last")


# ---------------------------------------------------------------- CSWC

# Canadian Survey on Working Conditions 2024 to 2025, public use microdata (fixed width text).
# Column positions are from the official layout file (CSWC2025_PUMF.dct), 1 based and inclusive.
CSWC_COLS = {
    "COWMAIN3": (13, 13), "NAICS8": (164, 165), "CSWCWT": (174, 185),
    "WLS_05": (142, 143), "WLS_06": (144, 145), "SE_10_1": (84, 84), "WI_05_2": (51, 52),
    "WTQ_45": (46, 46), "SE_05_2": (74, 75), "SE_15_2": (90, 91), "HS_10": (153, 153),
    "EXP_ASB": (96, 96), "HS_05": (152, 152), "PRP_05_2": (131, 131), "PRP_05_1": (130, 130),
    "WTQ_60": (48, 48),
}
CSWC_NAICS8 = {
    "01": "Agriculture, forestry, fishing and mining", "02": "Construction", "03": "Manufacturing",
    "04": "Retail, accommodation and food", "05": "Education and public administration",
    "06": "Health care and social assistance", "07": "Finance, real estate and professional services",
    "08": "All other industries",
}
# construct, variable, codes that count, valid codes, layer, plain description
CSWC_MEASURES = [
    ("cswc_job_satisfied", "WLS_05", range(8, 11), range(0, 11), "how people feel",
     "Rated job satisfaction 8 to 10 out of 10"),
    ("cswc_wlb_satisfied", "WLS_06", range(8, 11), range(0, 11), "how people feel",
     "Rated work life balance satisfaction 8 to 10 out of 10"),
    ("cswc_enough_time", "SE_10_1", (1, 2), range(1, 6), "workplace",
     "Enough time to get the job done always or most of the time"),
    ("cswc_tight_deadlines", "WI_05_2", (1, 2, 3), range(1, 7), "workplace",
     "Tight deadlines at least three quarters of the time"),
    ("cswc_unpaid_work", "WTQ_45", (1, 2, 3), range(1, 6), "workplace",
     "Unpaid work in free time several times a month or more"),
    ("cswc_manager_support", "SE_05_2", (1, 2), range(1, 6), "workplace",
     "Manager helps and supports always or most of the time"),
    ("cswc_recognition", "SE_15_2", (1, 2), range(1, 6), "workplace",
     "Boss gives praise and recognition (agree)"),
    ("cswc_health_harm", "HS_10", (1,), (1, 2), "how people feel",
     "Health problem caused or made worse by the job in the last 12 months"),
    ("cswc_mistreatment", "EXP_ASB", (1,), (1, 2), "workplace",
     "Experienced workplace mistreatment in the last 12 months"),
    ("cswc_mental_fair_poor", "HS_05", (4, 5), range(1, 6), "how people feel",
     "Rates own mental health fair or poor"),
    ("cswc_job_loss_risk", "PRP_05_2", (1, 2), range(1, 6), "bigger picture",
     "Thinks they might lose their job in the next 6 months (agree)"),
    ("cswc_career_prospects", "PRP_05_1", (1, 2), range(1, 6), "workplace",
     "Job offers good prospects for career advancement (agree)"),
    ("cswc_hard_time_off", "WTQ_60", (3, 4), range(1, 5), "workplace",
     "Difficult to take an hour or two off for personal or family matters"),
]


def cswc_file(raw_dir):
    """Find the main CSWC PUMF data file: the largest CSWC .txt that is not a README
    or the bootstrap weights file."""
    found = []
    for root, _, names in os.walk(raw_dir):
        for n in names:
            low = n.lower()
            if (low.startswith("cswc") and "pumf" in low and low.endswith(".txt")
                    and "bsw" not in low and "readme" not in low and "lisez" not in low):
                p = os.path.join(root, n)
                found.append((os.path.getsize(p), p))
    found = [f for f in found if f[0] > 100_000]   # real data file is several MB, READMEs are small
    return max(found)[1] if found else None


def cswc(path):
    """Canadian Survey on Working Conditions 2024 to 2025: weighted shares for employees,
    overall, public vs private, and by the survey's 8 industry groups."""
    names = list(CSWC_COLS)
    specs = [(CSWC_COLS[c][0] - 1, CSWC_COLS[c][1]) for c in names]
    df = pd.read_fwf(path, colspecs=specs, names=names, dtype=str, encoding="latin-1")
    log(f"  CSWC rows in file: {len(df):,}")
    df["w"] = pd.to_numeric(df["CSWCWT"], errors="coerce")
    df = df[df["COWMAIN3"].isin(["1", "2"]) & df["w"].notna()].copy()   # employees only
    log(f"  employees kept: {len(df):,} (self employed excluded)")
    if df.empty:
        log("  no employee rows found: check that this is the CSWC data file, not a README")
        return []
    df["sector"] = df["COWMAIN3"].map({"1": "Public employees", "2": "Private employees"})
    df["group"] = df["NAICS8"].str.zfill(2).map(CSWC_NAICS8)

    groups = [("All industries", "All employees", pd.Series(True, index=df.index))]
    for s in ("Public employees", "Private employees"):
        groups.append(("All industries", s, df["sector"] == s))
    for code, g in CSWC_NAICS8.items():
        groups.append((g, "CSWC industry group", df["group"] == g))

    out = []
    for construct, var, hit, valid, layer, desc in CSWC_MEASURES:
        v = pd.to_numeric(df[var], errors="coerce")
        ok = v.isin(list(valid))
        recs = []
        for ind, sub, m in groups:
            sel = m & ok
            n = int(sel.sum())
            if n < 30:          # too few respondents for a stable estimate
                continue
            share = 100 * df.loc[sel & v.isin(list(hit)), "w"].sum() / df.loc[sel, "w"].sum()
            recs.append({"YEAR": "2025", "VALUE": round(share, 1), "industry": ind, "sub": sub,
                         "note": f"CSWC 2024 to 2025, employees, {n:,} respondents. {desc}."})
        r = pd.DataFrame(recs)
        part = rows(r, "CSWC", layer, construct, "% of employees", f"{var}: {desc}",
                    industry="industry", subgroup="sub")
        out.append(part)
        tot = r[r["sub"] == "All employees"]["VALUE"]
        pub = r[r["sub"] == "Public employees"]["VALUE"]
        prv = r[r["sub"] == "Private employees"]["VALUE"]
        log(f"  {construct}: all {tot.iloc[0] if len(tot) else 'n/a'}%, public "
            f"{pub.iloc[0] if len(pub) else 'n/a'}%, private {prv.iloc[0] if len(prv) else 'n/a'}%")
    return out


# ---------------------------------------------------------------- main

def standardize(df):
    """standardized_value = percentile rank (0 to 100) of each industry within the same
    construct, year and province, across the 16 industry groups (All industries excluded)."""
    df["standardized_value"] = pd.NA
    mask = (df["industry_naics"] != "") & (df["industry_naics"] != "All industries")
    mask &= df["province_state"].isin(["", "Canada"])
    grp = df[mask].groupby(["construct", "observation_date"])["raw_value"]
    df.loc[mask, "standardized_value"] = (grp.rank(pct=True) * 100).round(1)
    return df


COLUMNS = ["source_id", "observation_date", "country", "province_state", "industry_naics", "industry_code",
           "architecture_layer", "construct", "subgroup", "raw_variable", "raw_value", "standardized_value",
           "unit", "notes"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="raw", help="folder with StatCan CSVs (default: raw)")
    p.add_argument("--out", default="data/signals.csv")
    p.add_argument("--download", action="store_true", help="download missing StatCan tables")
    p.add_argument("--skip-big", action="store_true", help="skip the 1 GB job leavers table")
    p.add_argument("--from-outputs", nargs=2, metavar=("SUMMARY_CSV", "EXTRA_CSV"))
    a = p.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.from_outputs:
        df = from_outputs(*a.from_outputs)
    else:
        os.makedirs(a.raw_dir, exist_ok=True)
        frames = []
        for pid, fn, big in TABLES:
            if big and a.skip_big:
                log(f"{pid}: skipped (--skip-big)")
                continue
            log(f"{pid}: {fn.__doc__.strip().splitlines()[0]}")
            path = get_table(pid, a.raw_dir, a.download)
            if not path:
                continue
            try:
                got = fn(path)
            except Exception as ex:  # keep going so one odd table does not stop the build
                log(f"  ERROR in {pid}: {ex}")
                continue
            n = sum(len(f) for f in got)
            log(f"  {n} rows")
            frames += got
        pfs = pses_files(a.raw_dir)
        if not pfs:
            log("PSES: no file found (put the PSES results CSV in raw/ or raw/new_downloads)")
        # Read files that carry question text first (they teach us text and department names),
        # but keep the main file first when removing duplicate years
        lookup = {"titles": {}, "depts": {}}
        results = {}
        for pf in sorted(pfs, key=lambda f: 0 if "principal" not in f.lower() else 1):
            log(f"PSES: {pf}")
            try:
                results[pf] = pses(pf, lookup)
            except Exception as ex:
                log(f"  ERROR in PSES: {ex}")
        pses_parts = [r for pf in pfs for r in results.get(pf, [])]
        if pses_parts:
            pp = pd.concat(pses_parts, ignore_index=True)
            pp = pp.drop_duplicates(subset=["construct", "observation_date", "subgroup"], keep="first")
            years = sorted(pp["observation_date"].unique())
            log(f"  PSES combined: {len(pp)} rows, survey years {', '.join(years)}")
            frames.append(pp)
        cf = cswc_file(a.raw_dir)
        if cf:
            log(f"CSWC: {cf}")
            try:
                frames += cswc(cf)
            except Exception as ex:
                log(f"  ERROR in CSWC: {ex}")
        else:
            log("CSWC: no file found (unzip the CSWC PUMF into raw/new_downloads/cswc)")
        if not frames:
            sys.exit("No tables processed. Put CSVs in raw/ or use --download.")
        df = pd.concat(frames, ignore_index=True)

    df["raw_value"] = pd.to_numeric(df["raw_value"], errors="coerce")
    df = df.dropna(subset=["raw_value"])
    df["observation_date"] = df["observation_date"].astype(str)
    df = df.fillna({"province_state": "", "industry_naics": "", "industry_code": "", "subgroup": "", "notes": ""})
    df = standardize(df)
    df = df[COLUMNS].sort_values(["construct", "industry_naics", "subgroup", "province_state", "observation_date"])
    df.to_csv(a.out, index=False)
    log(f"\nSaved {len(df)} rows to {a.out}")
    log(df.groupby(["source_id", "construct"]).size().to_string())


if __name__ == "__main__":
    main()
