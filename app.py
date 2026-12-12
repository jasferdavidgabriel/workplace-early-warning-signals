"""
Workplace Early Warning Signals: Intupact Group x Northeastern University capstone.

Run:  streamlit run app.py
Data: data/signals.csv, built by pipeline/build_signals.py (Common Data Schema).
Optional: data/pses_department_scores.csv with columns department, year, measure, value.
"""

import os

import numpy as np

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = os.path.join(os.path.dirname(__file__), "data", "signals.csv")
PSES = os.path.join(os.path.dirname(__file__), "data", "pses_department_scores.csv")

# Chart palette (validated for colour blindness and contrast on white).
BLUE, ORANGE, VIOLET = "#0A7FA8", "#E8681F", "#6A4CE2"
BENCH = "#9AA5AE"          # benchmark / comparison lines, always labelled
INK, MUTED, GRID = "#1F2A30", "#5F6B72", "#E6EBEE"

# Plain language name, what it means, and which direction signals risk (+1 higher is worse).
SIGNALS = {
    "absence_rate": ("Time off", "Share of full time employees off work in a typical week", +1, "What people do"),
    "illness_absence_rate": ("Sick leave share", "Share off work because of their own illness in a typical week", +1, "What people do"),
    "illness_days": ("Sick days", "Days lost to own illness per worker per year", +1, "What people do"),
    "family_days": ("Family days", "Days lost to personal or family reasons per worker per year", +1, "What people do"),
    "total_days_lost": ("Total days lost", "All days lost per worker per year", +1, "What people do"),
    "short_tenure_share": ("New in job", "Share of employees in their job 12 months or less", +1, "What people do"),
    "avg_tenure_months": ("Time in job", "Average months in current job", -1, "What people do"),
    "vacancy_rate": ("Outside opportunity", "Share of positions vacant in the industry (pull to leave)", +1, "Bigger picture"),
    "employment": ("Employees", "Number of employees, thousands", 0, "Bigger picture"),
    "dissatisfied_leaver_share": ("Unhappy quitting", "Share of job leavers who left because they were dissatisfied", +1, "What people do"),
    "pses_intent_to_leave": ("Intent to leave", "Share of federal employees who intend to leave their position", 0, "How people feel"),
    "pses_workload": ("Manageable workload", "Share of federal employees positive about their workload", 0, "Workplace"),
    "pses_recognition": ("Recognition", "Share of federal employees positive about recognition", 0, "Workplace"),
    "pses_work_life": ("Work life balance", "Share of federal employees positive about work life balance support", 0, "Workplace"),
    "pses_tools": ("Tools and equipment", "Share of federal employees positive about tools and equipment", 0, "Workplace"),
}
CSWC_SIGNALS = {
    "cswc_job_satisfied": ("Highly satisfied with job", "Rated job satisfaction 8 to 10 out of 10", -1, "How people feel"),
    "cswc_wlb_satisfied": ("Highly satisfied with work life balance", "Rated work life balance 8 to 10 out of 10", -1, "How people feel"),
    "cswc_enough_time": ("Enough time to do the job", "Enough time to get the job done always or most of the time", -1, "Workplace"),
    "cswc_tight_deadlines": ("Tight deadlines most of the time", "Tight deadlines at least three quarters of the time", +1, "Workplace"),
    "cswc_unpaid_work": ("Unpaid work in free time", "Unpaid work in free time several times a month or more", +1, "Workplace"),
    "cswc_manager_support": ("Supportive manager", "Manager helps and supports always or most of the time", -1, "Workplace"),
    "cswc_recognition": ("Praise from boss", "Boss gives praise and recognition (agree)", -1, "Workplace"),
    "cswc_health_harm": ("Health harmed by the job", "Health problem caused or made worse by the job, last 12 months", +1, "How people feel"),
    "cswc_mistreatment": ("Workplace mistreatment", "Experienced workplace mistreatment, last 12 months", +1, "Workplace"),
    "cswc_mental_fair_poor": ("Fair or poor mental health", "Rates own mental health fair or poor", +1, "How people feel"),
    "cswc_job_loss_risk": ("Fears losing job", "Thinks they might lose their job in the next 6 months", +1, "Bigger picture"),
    "cswc_career_prospects": ("Good career prospects", "Job offers good prospects for career advancement", -1, "Workplace"),
    "cswc_hard_time_off": ("Hard to take time off", "Difficult to take an hour or two off for personal or family matters", +1, "Workplace"),
}
SIGNALS.update(CSWC_SIGNALS)
# Our 16 Labour Force Survey industries mapped onto the survey's 8 broader groups
TO_CSWC8 = {
    "Agriculture": "Agriculture, forestry, fishing and mining", "Natural resources": "Agriculture, forestry, fishing and mining",
    "Construction": "Construction", "Manufacturing": "Manufacturing",
    "Wholesale and retail trade": "Retail, accommodation and food", "Accommodation and food services": "Retail, accommodation and food",
    "Educational services": "Education and public administration", "Public administration": "Education and public administration",
    "Health care and social assistance": "Health care and social assistance",
    "Finance, insurance and real estate": "Finance, real estate and professional services",
    "Professional, scientific and technical services": "Finance, real estate and professional services",
    "Utilities": "All other industries", "Transportation and warehousing": "All other industries",
    "Information, culture and recreation": "All other industries",
    "Business, building and other support services": "All other industries", "Other services": "All other industries",
}
PSES_CONSTRUCTS = ["pses_intent_to_leave", "pses_workload", "pses_recognition", "pses_work_life", "pses_tools"]
LAYERS = [
    ("Workplace", "Workload, recognition, leadership, tools", "Employee survey (PSES), Working Conditions survey (CSWC)"),
    ("How people feel", "Stress, trust, intent to leave", "PSES, CSWC"),
    ("What people do", "Time off, sick days, changing jobs, quitting", "Labour Force Survey"),
    ("Bigger picture", "Job openings, hiring, labour market", "Job Vacancy and Wage Survey, LFS"),
]

st.set_page_config(page_title="Workplace Early Warning Signals", page_icon="📊", layout="wide")
st.markdown("""
<style>
  /* Layout and type */
  .block-container {padding-top: 3.4rem; padding-bottom: 4rem; max-width: 1180px;}
  h1 {font-size: 2.05rem !important; font-weight: 700 !important; letter-spacing: -0.01em; margin-bottom: 0.2rem !important;}
  h2 {font-size: 1.3rem !important; font-weight: 650 !important; margin-top: 2.2rem !important; margin-bottom: 0.3rem !important;}
  p, li {line-height: 1.55;}
  .kicker {font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #0A7FA8; margin-bottom: 0.15rem;}
  .lede {font-size: 1.04rem; color: #3C4850; max-width: 860px; margin: 0.4rem 0 0.6rem 0;}
  .sub {color: #5F6B72; font-size: 0.95rem; margin: 0 0 0.8rem 0; max-width: 860px;}
  .note {color: #5F6B72; font-size: 0.85rem; margin-top: 0.3rem;}
  hr.rule {border: none; border-top: 1px solid #E3E8EB; margin: 2.2rem 0 0.4rem 0;}

  /* Cards in an equal height grid */
  .grid {display: grid; gap: 16px; margin: 0.6rem 0 0.4rem 0;}
  .g2 {grid-template-columns: repeat(2, minmax(0, 1fr));}
  .g4 {grid-template-columns: repeat(4, minmax(0, 1fr));}
  .g3 {grid-template-columns: repeat(3, minmax(0, 1fr));}
  .card .big {font-size: 2.2rem; font-weight: 700; line-height: 1.1; margin-bottom: 4px;}
  .big.good {color: #075E7C;} .big.mid {color: #8A6208;} .big.warn {color: #B4531A;}
  @media (max-width: 900px) {.g2, .g3, .g4 {grid-template-columns: 1fr;}}
  .card {background: #FFFFFF; border: 1px solid #E3E8EB; border-radius: 12px; padding: 18px 20px;
         display: flex; flex-direction: column;}
  .card.tint {background: #F6F8FA;}
  .card .num {display: inline-flex; align-items: center; justify-content: center; width: 28px; height: 28px;
              border-radius: 50%; background: #0A7FA8; color: #fff; font-weight: 700; font-size: 0.85rem; margin-bottom: 12px;}
  .card .num.alt {background: #E8681F;}
  .card h4 {margin: 0 0 6px 0; font-size: 1.02rem; font-weight: 650; color: #1F2A30;}
  .card p {margin: 0 0 8px 0; color: #5F6B72; font-size: 0.92rem;}
  .card .label {font-size: 0.75rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; color: #8A959C; margin: 6px 0 2px 0;}
  .card ul, .card ol {margin: 4px 0 0 0; padding-left: 20px; color: #3C4850; font-size: 0.92rem;}
  .card li {margin-bottom: 6px;}
  .card .foot {margin-top: auto; padding-top: 12px;}
  .card p.fixed {min-height: 2.9em;}
  .card .src {min-height: 4.4em;}

  /* Status pills: icon plus text, never colour alone */
  .pill {display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 0.78rem; font-weight: 650; white-space: nowrap;}
  .p-good {background: #E3F1F6; color: #075E7C;}
  .p-warn {background: #FBE3D3; color: #7A3410;}
  .p-mid {background: #FDF0D5; color: #6B4A06;}
  .p-early {background: #ECE7FB; color: #43308F;}
  .p-none {background: #EEF0F2; color: #4A555C;}

  /* Key finding box */
  .callout {border: 1px solid #CFE3EC; background: #F3F9FC; border-radius: 12px; padding: 14px 18px; margin: 6px 0 14px 0;}
  .callout .lab {font-size: 0.74rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; color: #0A7FA8; margin-bottom: 4px;}
  .callout p {margin: 0; color: #1F2A30;}
  .callout.warn {border-color: #F3D2BC; background: #FDF6F1;}
  .callout.warn .lab {color: #B4531A;}

  /* Clean tables */
  table.t {width: 100%; border-collapse: collapse; font-size: 0.93rem; margin: 0.4rem 0 0.6rem 0;}
  table.t th {text-align: left; color: #5F6B72; font-weight: 650; font-size: 0.76rem; text-transform: uppercase;
              letter-spacing: 0.05em; border-bottom: 1px solid #D5DDE2; padding: 10px 12px;}
  table.t td {padding: 12px; border-bottom: 1px solid #EEF1F3; vertical-align: top; color: #1F2A30;}
  table.t td.n, table.t th.n {text-align: right; font-variant-numeric: tabular-nums;}
  table.t td.muted {color: #5F6B72;}
  table.t tr:last-child td {border-bottom: none;}

  /* Sidebar */
  section[data-testid="stSidebar"] {background: #F6F8FA; border-right: 1px solid #E3E8EB;}
  .brand {font-weight: 700; font-size: 1.05rem; color: #1F2A30; line-height: 1.3;}
  .brand-sub {font-size: 0.82rem; color: #5F6B72; margin-top: 2px;}
  .side-meta {font-size: 0.8rem; color: #5F6B72; line-height: 1.6;}

  /* Hide developer toolbar for client viewing */
  [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {visibility: hidden; height: 0;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data

@st.cache_data
def load():
    if not os.path.exists(DATA):
        return pd.DataFrame()
    df = pd.read_csv(DATA, dtype={"observation_date": str}, keep_default_na=False)
    df["raw_value"] = pd.to_numeric(df["raw_value"], errors="coerce")
    df["year"] = df["observation_date"].str[:4].astype(int)
    return df


@st.cache_data
def load_pses():
    if not os.path.exists(PSES):
        return pd.DataFrame()
    p = pd.read_csv(PSES)
    p.columns = [c.strip().lower() for c in p.columns]
    return p


df = load()
if df.empty:
    st.error("No data found. Run `python3 pipeline/build_signals.py --download` first, "
             "then reload this page.")
    st.stop()

industry = df[(df["industry_naics"] != "") & (df["province_state"].isin(["", "Canada"])) & (df["subgroup"] == "")]
industries = sorted(i for i in industry["industry_naics"].unique() if i != "All industries")
has_industry = len(industries) >= 5
loaded = set(df["construct"])


def series(construct, **filters):
    d = df[df["construct"] == construct]
    for k, v in filters.items():
        d = d[d[k] == v]
    return d.sort_values("year")


def label(c):
    return SIGNALS.get(c, (c,))[0]


SIGNALS["employment_growth"] = ("Hiring growth", "Change in number of employees from the year before (%)", 0, "Bigger picture")
RISK_UP = {c for c, v in SIGNALS.items() if v[2] == 1}
RISK_DOWN = {c for c, v in SIGNALS.items() if v[2] == -1}
OUTCOMES = ["short_tenure_share", "absence_rate", "illness_days"]


@st.cache_data
def industry_panel(frame):
    """One row per industry and year, one column per signal, plus next year changes."""
    ind = frame[(frame["industry_naics"] != "") & (frame["industry_naics"] != "All industries")
                & (frame["province_state"].isin(["", "Canada"])) & (frame["subgroup"] == "")]
    w = ind.pivot_table(index=["industry_naics", "year"], columns="construct", values="raw_value").reset_index()
    w = w.sort_values(["industry_naics", "year"])
    if "employment" in w:
        w["employment_growth"] = w.groupby("industry_naics")["employment"].pct_change() * 100
    for o in OUTCOMES:
        if o in w:
            w[f"next_{o}"] = w.groupby("industry_naics")[o].shift(-1) - w[o]
            # Same change, minus the average change across all industries that year. This removes
            # nationwide swings (COVID, the 2022 labour market) so industries are compared like for like.
            w[f"next_{o}_within"] = w[f"next_{o}"] - w.groupby("year")[f"next_{o}"].transform("mean")
    return w


ABSENCE_FAMILY = {"absence_rate", "illness_days", "family_days", "total_days_lost", "illness_absence_rate"}
TENURE_FAMILY = {"short_tenure_share", "avg_tenure_months"}


def same_family(a, b):
    return (a in ABSENCE_FAMILY and b in ABSENCE_FAMILY) or (a in TENURE_FAMILY and b in TENURE_FAMILY)


def risk_flag(w, c):
    """True when an industry is on the concerning side of the middle industry that year."""
    med = w.groupby("year")[c].transform("median")
    return (w[c] < med) if c in RISK_DOWN else (w[c] > med)


def strength_word(r):
    a = abs(r)
    return "None" if a < 0.1 else "Weak" if a < 0.3 else "Moderate" if a < 0.5 else "Strong"


def chance_of_fluke(x_rank, y_rank, years, r_obs, n=2000, seed=7):
    """Share of within-year shuffles that produce a link at least as strong as the one observed.
    Shuffling within each year keeps the year structure, so nationwide swings cannot create a link."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x_rank, float)
    y = np.asarray(y_rank, float)
    groups = [np.where(years == yr)[0] for yr in np.unique(years)]
    hits = 0
    for _ in range(n):
        yp = y.copy()
        for g in groups:
            yp[g] = y[rng.permutation(g)]
        if abs(np.corrcoef(x, yp)[0, 1]) >= abs(r_obs) - 1e-12:
            hits += 1
    return (hits + 1) / (n + 1)


@st.cache_data
def lead_table(w, outcome, within=True):
    """Rank correlation between each signal this year and the change in the outcome next year.
    Signs are oriented so that + means 'a worse (or, for neutral signals, higher) signal is followed by
    a bigger rise'. within=True ranks industries within each year and removes the nationwide change.
    Consistency: the same test run separately for each pair of years, counting how often the sign agrees."""
    out = []
    target = f"next_{outcome}_within" if within else f"next_{outcome}"
    for c in [c for c in w.columns if c in SIGNALS and c not in ("employment", outcome, "total_days_lost", "illness_absence_rate")]:
        d = w[[c, target, "year"]].dropna()
        if len(d) < 12:
            continue
        x = d.groupby("year")[c].rank(pct=True) if within else d[c].rank()
        xr, yr = x.rank(), d[target].rank()
        r = xr.corr(yr)
        p_chance = chance_of_fluke(xr.values, yr.values, d["year"].values, r)
        flip = -1 if c in RISK_DOWN else 1
        r *= flip
        per_year = [flip * g[c].rank().corr(g[target].rank()) for _, g in d.groupby("year") if len(g) >= 8]
        per_year = [v for v in per_year if pd.notna(v)]
        agree = sum(1 for v in per_year if (v > 0) == (r > 0) and v != 0)
        share = agree / len(per_year) if per_year else 0
        related = same_family(c, outcome)
        if related:
            verdict = "Related measure"
        elif abs(r) >= 0.3 and share >= 0.7 and p_chance < 0.05:
            verdict = "Usable lead"
        elif abs(r) >= 0.1 and share >= 0.7 and p_chance < 0.10:
            verdict = "Promising"
        else:
            verdict = "Not reliable"
        out.append({"Signal": label(c), "construct": c, "Link with next year change": round(r, 2),
                    "Strength": strength_word(r), "Years agreeing": agree, "Years tested": len(per_year),
                    "Chance": round(p_chance, 3),
                    "Verdict": verdict, "Industry years": len(d),
                    "Note": "Related measure: may just show high years falling back" if related else ""})
    return pd.DataFrame(out).sort_values("Link with next year change", key=abs, ascending=False) if out else pd.DataFrame()


VERDICT_TONE = {"Usable lead": "good", "Promising": "mid", "Not reliable": "none", "Related measure": "none"}
SCORE_FAMILIES = [
    ("Absence", ["absence_rate", "illness_days", "family_days"], "Time off, sick days and family days combined"),
    ("Job churn", ["short_tenure_share", "avg_tenure_months"], "Share new in their job and average time in job"),
    ("Outside pull", ["vacancy_rate"], "Job vacancies in the industry"),
]


def score_levels(w, year):
    """Scorecard for one year: each industry's average percentile per signal family, and its third
    (Low, Medium, High) among industries. Related measures are averaged so one issue counts once."""
    cur = w[w["year"] == year].set_index("industry_naics")
    fam_pct, fam_used = {}, []
    for name, members, _ in SCORE_FAMILIES:
        cols = [c for c in members if c in cur.columns and cur[c].notna().any()]
        if not cols:
            continue
        parts = []
        for c in cols:
            pc = cur[c].rank(pct=True)
            parts.append(1 - pc + 1 / len(pc) if c in RISK_DOWN else pc)
        fam_pct[name] = pd.concat(parts, axis=1).mean(axis=1)
        fam_used.append(name)
    fp = pd.DataFrame(fam_pct)
    lvl = fp.apply(lambda s: pd.cut(s.rank(pct=True), [0, 1 / 3, 2 / 3, 1.01], labels=["Low", "Medium", "High"]))
    return cur, fp, lvl, fam_used


def ordinal(n):
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def dept_link(x, y):
    """Rank correlation across departments plus the chance of a fluke from random shuffles."""
    d = pd.concat([x, y], axis=1).dropna()
    if len(d) < 10:
        return None
    xr, yr = d.iloc[:, 0].rank(), d.iloc[:, 1].rank()
    r = xr.corr(yr)
    p = chance_of_fluke(xr.values, yr.values, np.zeros(len(d)), r, n=2000, seed=5)
    return r, p, len(d), d


def link_verdict(r, p):
    """Expected direction is negative: worse ratings go with more intent to leave."""
    if r <= -0.3 and p < 0.05:
        return "Clear link", "good"
    if r <= -0.1 and p < 0.10:
        return "Weak link", "mid"
    if r >= 0.1 and p < 0.10:
        return "Opposite of expected", "warn"
    return "No clear link", "none"


PHRASE = {
    "absence_rate": "more time off", "illness_days": "more sick days", "family_days": "more family days",
    "short_tenure_share": "more staff new in their job", "avg_tenure_months": "shorter average time in job",
    "vacancy_rate": "more job openings", "employment_growth": "faster hiring growth",
    "dissatisfied_leaver_share": "more unhappy quitting",
}
OUTCOME_PHRASE = {"short_tenure_share": "the share of staff new in their job", "absence_rate": "time off",
                  "illness_days": "sick days"}


def chance_text(p):
    if p < 0.01:
        return "under 1%"
    return f"{p * 100:.1f}%" if p < 0.2 else f"{p * 100:.0f}%"


def describe_link(row, outcome):
    """Plain sentence for one signal to outcome link."""
    c, r = row["construct"], row["Link with next year change"]
    change = "a bigger rise" if r > 0 else "a smaller rise"
    return (f"industries with {PHRASE.get(c, label(c).lower())} saw {change} in "
            f"{OUTCOME_PHRASE.get(outcome, label(outcome).lower())} the next year ({r:+.2f}, same direction in "
            f"{row['Years agreeing']} of {row['Years tested']} years, {chance_text(row['Chance'])} chance of a fluke)")


OUTCOME_UNIT = {"short_tenure_share": "percentage points", "absence_rate": "percentage points",
                "illness_days": "days per worker"}


@st.cache_data
def combo_table(w, outcome, within=True, n_perm=1000, seed=11):
    """For every pair of signals from different families: does 'both concerning' come before a bigger
    next year change than the stronger signal alone?
    Extra = mean change when both are concerning minus the larger of the two single-signal means.
    Consistency: the same comparison run year by year. Chance: share of within-year shuffles of the
    outcome that produce an extra at least this large (one sided, since we test 'adds warning')."""
    target = f"next_{outcome}_within" if within else f"next_{outcome}"
    cands = [c for c in w.columns if c in SIGNALS and c not in ("employment", "total_days_lost", "illness_absence_rate")
             and not same_family(c, outcome) and c != outcome and w[c].notna().sum() >= 12]
    rng = np.random.default_rng(seed)
    out = []
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            if same_family(a, b):
                continue
            d = w[[a, b, target, "year"]].dropna()
            if len(d) < 20:
                continue
            fa, fb = risk_flag(d, a).values, risk_flag(d, b).values
            both = fa & fb
            if both.sum() < 5:
                continue
            y = d[target].values.astype(float)
            years = d["year"].values
            base = y.mean()
            ea, eb, e2 = y[fa].mean() - base, y[fb].mean() - base, y[both].mean() - base
            extra = e2 - max(ea, eb)
            # year by year
            per = []
            for yr in np.unique(years):
                m = years == yr
                if (both & m).sum() and (fa & m).sum() and (fb & m).sum():
                    per.append(y[both & m].mean() - max(y[fa & m].mean(), y[fb & m].mean()))
            agree = sum(1 for v in per if v > 0)
            # chance: shuffle the outcome within each year
            Y = np.tile(y, (n_perm, 1))
            for yr in np.unique(years):
                idx = np.where(years == yr)[0]
                Y[:, idx] = rng.permuted(Y[:, idx], axis=1)
            ext_perm = Y[:, both].mean(1) - np.maximum(Y[:, fa].mean(1), Y[:, fb].mean(1))
            p_chance = (np.sum(ext_perm >= extra - 1e-12) + 1) / (n_perm + 1)
            share = agree / len(per) if per else 0
            n_both = int(both.sum())
            if extra > 0 and share >= 0.7 and p_chance < 0.05 and n_both >= 10:
                verdict = "Usable lead"
            elif extra > 0 and share >= 0.7 and p_chance < 0.10 and n_both >= 10:
                verdict = "Promising"
            else:
                verdict = "Not reliable"
            out.append({"Signal pair": f"{label(a)} + {label(b)}", "a": a, "b": b,
                        "Both concerning": round(e2, 2), "Signal A concerning": round(ea, 2),
                        "Signal B concerning": round(eb, 2), "Best single signal": round(max(ea, eb), 2),
                        "Extra from combining": round(extra, 2), "Years agreeing": agree, "Years tested": len(per),
                        "Chance": round(p_chance, 3), "Verdict": verdict, "Industry years with both": n_both})
    if not out:
        return pd.DataFrame()
    return pd.DataFrame(out).sort_values("Extra from combining", ascending=False)


def describe_combo(row, outcome):
    unit = OUTCOME_UNIT.get(outcome, "")
    return (f"industries with {PHRASE.get(row['a'], label(row['a']).lower())} and "
            f"{PHRASE.get(row['b'], label(row['b']).lower())} saw {OUTCOME_PHRASE.get(outcome, label(outcome).lower())} "
            f"rise {row['Both concerning']:+.2f} {unit} above average the next year, compared with "
            f"{row['Best single signal']:+.2f} for the stronger signal alone ({row['Years agreeing']} of "
            f"{row['Years tested']} years, {chance_text(row['Chance'])} chance of a fluke)")


# ---------------------------------------------------------------- chart helpers

def base_layout(fig, title, ytitle="", height=360, yrange=None):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left"),
        height=height, margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=INK, size=12), hovermode="x unified",
        legend=dict(orientation="h", y=-0.15, x=0, font=dict(color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED), dtick=1)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED),
                     title=dict(text=ytitle, font=dict(color=MUTED, size=11)), range=yrange)
    return fig


def line_chart(lines, title, ytitle="", height=360, yrange=None, fmt=".1f"):
    """lines: list of (name, frame with year/raw_value, colour)."""
    fig = go.Figure()
    for name, d, colour in lines:
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d["year"], y=d["raw_value"], name=name, mode="lines+markers",
            line=dict(color=colour, width=2, dash="dot" if colour == BENCH else "solid"),
            marker=dict(size=8, color=colour, line=dict(color="white", width=2)),
            hovertemplate=f"{name}: %{{y:{fmt}}}<extra></extra>"))
        last = d.iloc[-1]
        fig.add_annotation(x=last["year"], y=last["raw_value"], text=f"{last['raw_value']:{fmt}}",
                           showarrow=False, xanchor="left", xshift=8, font=dict(color=INK, size=11))
    return base_layout(fig, title, ytitle, height, yrange)


def bar_chart(names, values, title, highlight=(), fmt=".1f", height=420, xtitle=""):
    colours = [ORANGE if n in highlight else (INK if n in ("All industries", "Canada") else BLUE) for n in names]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker=dict(color=colours, cornerradius=4),
        text=[f"{v:{fmt}}" for v in values], textposition="outside", textfont=dict(color=INK, size=11),
        hovertemplate="%{y}: %{x:" + fmt + "}<extra></extra>", cliponaxis=False))
    fig = base_layout(fig, title, height=height)
    fig.update_layout(hovermode="closest", showlegend=False, bargap=0.35)
    fig.update_xaxes(dtick=None, gridcolor=GRID, showgrid=True, title=dict(text=xtitle, font=dict(color=MUTED, size=11)))
    fig.update_yaxes(gridcolor="white", tickfont=dict(color=INK))
    return fig


def show_table(frame, caption="Show the numbers"):
    with st.expander(caption):
        st.dataframe(frame, use_container_width=True, hide_index=True)



def html(s):
    st.markdown(s, unsafe_allow_html=True)


def page_header(kicker, title, lede):
    html(f"<div class='kicker'>{kicker}</div>")
    st.title(title)
    html(f"<p class='lede'>{lede}</p>")


def section(title, sub=None):
    st.header(title, anchor=False)
    if sub:
        html(f"<p class='sub'>{sub}</p>")


def sub_section(title, sub=None):
    html(f"<h4 style='margin:1.6rem 0 .3rem'>{title}</h4>" + (f"<p class='sub'>{sub}</p>" if sub else ""))


def callout(text, label="Key finding", tone=""):
    html(f"<div class='callout {tone}'><div class='lab'>{label}</div><p>{text}</p></div>")


def pill(text, tone):
    return f"<span class='pill p-{tone}'>{text}</span>"


def table_html(headers, rows, numeric=(), widths=None):
    """headers: list of str; rows: list of lists (cells may contain HTML); numeric: column indexes to right align."""
    cols = "".join(f"<col style='width:{w}'>" for w in widths) if widths else ""
    head = "".join(f"<th class='{'n' if i in numeric else ''}'>{h}</th>" for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f"<td class='{'n' if i in numeric else ''}'>{c}</td>" for i, c in enumerate(r)) + "</tr>"
                   for r in rows)
    return f"<table class='t'><colgroup>{cols}</colgroup><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def card(title, body="", num=None, items=None, ordered=False, foot="", tint=False, alt=False, fixed=False):
    parts = [f"<div class='card{' tint' if tint else ''}'>"]
    if num is not None:
        parts.append(f"<div class='num{' alt' if alt else ''}'>{num}</div>")
    parts.append(f"<h4>{title}</h4>")
    if body:
        parts.append(f"<p class='{'fixed' if fixed else ''}'>{body}</p>")
    if items:
        tag = "ol" if ordered else "ul"
        parts.append(f"<{tag}>" + "".join(f"<li>{i}</li>" for i in items) + f"</{tag}>")
    if foot:
        parts.append(f"<div class='foot'>{foot}</div>")
    parts.append("</div>")
    return "".join(parts)


def grid(cards, cols=4):
    html(f"<div class='grid g{cols}'>" + "".join(cards) + "</div>")


SOURCE_NAMES = {
    "LFS_14100191": ("Labour Force Survey", "14-10-0191-01", "Absence by industry"),
    "LFS_14100054": ("Labour Force Survey", "14-10-0054-01", "Job tenure by industry and province"),
    "JVWS_14100400": ("Job Vacancy and Wage Survey", "14-10-0400-01", "Job vacancies by industry"),
    "LFS_14100196": ("Labour Force Survey", "14-10-0196-01", "Absence by public and private sector"),
    "LFS_14100027": ("Labour Force Survey", "14-10-0027-01", "Employment by class of worker"),
    "LFS_14100125": ("Labour Force Survey", "14-10-0125-01", "Reasons for leaving a job"),
    "PSES": ("Public Service Employee Survey", "", "Federal employee survey by department"),
    "CSWC": ("Canadian Survey on Working Conditions", "", "Working conditions for all employees"),
}


# ---------------------------------------------------------------- pages

def page_start():
    page_header("Intupact Group × Northeastern University", "Workplace Early Warning Signals",
                "Can we spot workplace problems before they show up as turnover, absence or lost productivity? "
                "This dashboard brings public Canadian data together around that question. It is designed to point "
                "to <b>where to look</b> and <b>what to ask</b>, not to predict outcomes for any one organization.")

    section("How problems build up", "The project follows four layers, from conditions at work to visible outcomes. "
            "Conditions in the wider labour market can amplify every step.")
    cards = []
    for i, (name, what, src) in enumerate(LAYERS):
        have = [label(c) for c, v in SIGNALS.items() if v[3] == name and c in loaded]
        n = len(have)
        status = pill(f"✓ {n} signal{'s' if n != 1 else ''} loaded", "good") if have else pill("○ Not loaded yet", "none")
        cards.append(card(name, what, num=i + 1, fixed=True,
                          foot=f"<div class='label'>Data</div><p class='src'>{src}</p>{status}"))
    grid(cards, 4)

    section("Four questions", "Pages 1 to 3 answer the first three. Page 4 applies the signals to the public sector, page 5 compares working conditions across all industries, and page 6 closes with what we would need to predict.")
    qs = [("Which signals come first?", "The strongest early signals, and where they are flashing now.", "Leading signals"),
          ("Are combinations stronger?", "Whether two signals together warn more than either alone.", "Signal combinations"),
          ("What can we confidently say?", "Assumptions tested against the data, and how strong the evidence is.", "Confidence check"),
          ("What would we need to predict?", "The data gaps, and how an organization diagnostic could work.", "Path to prediction")]
    grid([card(q, d, num=i + 1, alt=True, tint=True) for i, (q, d, m) in enumerate(qs)], 4)

    section("Data loaded")
    rows = []
    order = {s: i for i, s in enumerate(SOURCE_NAMES)}
    for src, g in sorted(df.groupby("source_id"), key=lambda kv: order.get(kv[0], 99)):
        survey, table, what = SOURCE_NAMES.get(src, (src, "", ""))
        sig = ", ".join(sorted({label(c) for c in g["construct"]}))
        y0, y1 = g["year"].min(), g["year"].max()
        if src == "CSWC":
            years = "2024 to 2025"          # one survey round that ran across both years
        else:
            years = str(y0) if y0 == y1 else f"{y0} to {y1}"
        rows.append([f"<b>{what}</b><br><span class='note'>{survey}</span>", sig, years, f"{len(g):,}"])
    html(table_html(["Dataset", "Signals", "Years", "Rows"], rows, numeric=(3,), widths=["34%", "40%", "14%", "12%"]))
    if not has_industry:
        callout("Industry level data is not loaded yet, so Leading signals and Signal combinations are waiting for it. "
                "Run <code>python3 pipeline/build_signals.py --download</code> to add it.", "Next step", "warn")


def need_industry():
    if not has_industry:
        st.info("This page needs the industry level data. Run `python3 pipeline/build_signals.py --download`, "
                "then reload.")
        return True
    return False


def page_signals():
    page_header("Question 1 of 4", "Which signals come first?",
                "A useful early warning signal moves <b>before</b> the problem does. For each signal, we check whether "
                "industries that scored worse on it this year saw a bigger rise in a problem <b>the following year</b>, "
                "and whether that held up year after year.")
    if need_industry():
        return
    w = industry_panel(df)
    outs = [o for o in OUTCOMES if f"next_{o}" in w]
    with st.expander("Analysis settings"):
        within = st.toggle("Compare industries within the same year (recommended)", value=True, key="lead_within_v2",
                           help="Removes nationwide swings such as COVID or the 2022 labour market, so each industry "
                                "is compared with the others in the same year.")
    tables = {o: lead_table(w, o, within) for o in outs}
    if all(t.empty for t in tables.values()):
        st.warning("Not enough years of data for this test yet.")
        return

    # 1. The answer in one view
    section("Every signal at a glance", "Each cell shows how strongly a signal this year lines up with the change in a "
            "problem next year, and in how many years it pointed the same way.")
    signals = []
    for t in tables.values():
        for c in t["construct"]:
            if c not in signals:
                signals.append(c)
    order = sorted(signals, key=lambda c: -max((abs(t.set_index("construct").loc[c, "Link with next year change"])
                                                for o, t in tables.items() if c in set(t["construct"])
                                                and not same_family(c, o)), default=0))
    rows = []
    for c in order:
        cells = [f"<b>{label(c)}</b><br><span class='note'>{SIGNALS[c][1]}</span>"]
        for o in outs:
            t = tables[o].set_index("construct")
            if c not in t.index or c == o:
                cells.append("<span class='note'>n/a</span>")
                continue
            r = t.loc[c]
            if r["Verdict"] == "Related measure":
                cells.append("<span class='note'>Related measure</span>")
            else:
                cells.append(f"<b>{r['Link with next year change']:+.2f}</b> &nbsp;{pill(r['Verdict'], VERDICT_TONE[r['Verdict']])}"
                             f"<br><span class='note'>{r['Years agreeing']} of {r['Years tested']} years agree"
                             f" · {chance_text(r['Chance'])} chance</span>")
        rows.append(cells)
    html(table_html(["Signal this year"] + [f"Next year: {label(o)}" for o in outs], rows,
                    widths=["31%"] + [f"{69 / len(outs):.0f}%"] * len(outs)))

    findings = []
    for o, t in tables.items():
        for _, r in t[t["Verdict"].isin(["Usable lead", "Promising"])].iterrows():
            findings.append((abs(r["Link with next year change"]), describe_link(r, o), r["Verdict"]))
    findings.sort(reverse=True)
    usable = any(v == "Usable lead" for _, _, v in findings)
    if findings:
        lead = findings[0][1]
        text = (f"{'At least one signal is a usable early warning.' if usable else 'No signal is strong enough to rely on alone.'} "
                f"The most consistent pattern: {lead}.")
        if len(findings) > 1:
            text += f" Also: {findings[1][1]}."
    else:
        text = "No signal is strong or consistent enough to act as an early warning on its own at industry level."
    callout(text)
    html("<p class='note'><b>How to read it.</b> A plus sign means a worse (or, for hiring growth, higher) signal this "
         "year was followed by a bigger rise next year. <b>Usable lead</b>: 0.3 or more, the same direction in at "
         "least 70% of years, and under 5% chance of a fluke. <b>Promising</b>: 0.1 to 0.3, consistent, and under 10% "
         "chance. <b>Chance</b>: how often a link this strong appears when industries are shuffled at random within "
         "each year. <b>Related measure</b>: part of the same family as the problem, so not counted.</p>")

    # 2. Look closer at one problem
    html("<hr class='rule'>")
    section("Look closer at one problem")
    outcome = st.radio("Problem to watch next year", outs, format_func=lambda o: f"{label(o)}: {SIGNALS[o][1].lower()}",
                       horizontal=True)
    lt = tables[outcome].sort_values("Link with next year change")
    colours = [BENCH if v in ("Related measure", "Not reliable") else (ORANGE if v == "Usable lead" else BLUE)
               for v in lt["Verdict"]]
    names = [s + " (related)" if n else s for s, n in zip(lt["Signal"], lt["Note"])]
    fig = go.Figure(go.Bar(
        x=lt["Link with next year change"], y=names, orientation="h", marker=dict(color=colours, cornerradius=4),
        text=[f"{v:+.2f}  ·  {a} of {n} yrs  ·  {chance_text(p)} chance" for v, a, n, p in
              zip(lt["Link with next year change"], lt["Years agreeing"], lt["Years tested"], lt["Chance"])],
        textposition="outside", textfont=dict(color=INK, size=11), cliponaxis=False,
        customdata=lt["Verdict"], hovertemplate="%{y}: %{x:+.2f}<br>%{customdata}<extra></extra>"))
    fig = base_layout(fig, f"Link with the change in {label(outcome).lower()} next year", height=80 + 48 * len(lt))
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_xaxes(dtick=None, range=[-1, 1], showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor=BENCH,
                     title=dict(text="−1 = smaller rise next year     0 = no link     +1 = bigger rise next year",
                                font=dict(color=MUTED, size=11)))
    fig.add_vrect(x0=-0.3, x1=0.3, fillcolor="#F2F5F7", opacity=0.6, line_width=0, layer="below")
    st.plotly_chart(fig, use_container_width=True)
    html("<p class='note'>Shaded band: too weak to rely on (below 0.3 either way). Blue: promising. Grey: not reliable or related.</p>")
    show_table(lt.drop(columns=["construct", "Note"]))

    # 3. Where signals are flashing now
    html("<hr class='rule'>")
    section("Where signals are flashing now", "Each industry compared with the other 15 on three areas. Related "
            "measures are combined, so one issue is not counted three times. <b>▲ High</b> means the most "
            "concerning third: the place to start asking questions.")
    years = sorted(w["year"].unique())
    year = st.select_slider("Year", options=years, value=years[-1])
    cur, fp, lvl, fam_used = score_levels(w, year)
    flagged = (lvl == "High").sum(axis=1)
    order = fp.assign(f=flagged, m=fp.mean(axis=1)).sort_values(["f", "m"], ascending=False).index
    badge = {"High": pill("▲ High", "warn"), "Medium": pill("● Medium", "none"), "Low": pill("▽ Low", "good")}
    rows = []
    for ind in order:
        g = cur.loc[ind, "employment_growth"] if "employment_growth" in cur.columns else None
        rows.append([f"<b>{ind}</b>", f"{flagged[ind]} of {len(fam_used)}"] +
                    [badge.get(str(lvl.loc[ind, n]), "") for n in fam_used] +
                    [f"{g:+.1f}%" if g is not None and pd.notna(g) else "<span class='note'>n/a</span>"])
    html(table_html(["Industry", "Areas flagged"] + fam_used + ["Hiring growth"], rows, numeric=(1, len(fam_used) + 2),
                    widths=["34%", "12%"] + ["14%"] * len(fam_used) + ["12%"]))
    html("<p class='note'>" + " &nbsp;·&nbsp; ".join(f"<b>{n}:</b> {d}" for n, _, d in SCORE_FAMILIES if n in fam_used) +
         ". Hiring growth is shown for context: on its own it is neither good nor bad.</p>")
    risk = [c for c in SIGNALS if (c in RISK_UP or c in RISK_DOWN) and c in w.columns
            and c not in ("total_days_lost", "illness_absence_rate")]
    piv = cur[risk]
    show_table(piv.round(1).reset_index().rename(columns={"industry_naics": "Industry", **{c: label(c) for c in piv.columns}}),
               "Show every signal")


def page_combinations():
    page_header("Question 2 of 4", "Are combinations stronger than single signals?",
                "For every pair of signals from <b>different</b> areas, we compare industries where <b>both</b> were "
                "concerning with industries where only the stronger one was. If the pair comes before a bigger rise "
                "next year, and that holds up year after year and against chance, the combination adds warning.")
    if need_industry():
        return
    w = industry_panel(df)
    outs = [o for o in OUTCOMES if f"next_{o}" in w]
    with st.expander("Analysis settings"):
        within = st.toggle("Compare industries within the same year (recommended)", value=True, key="combo_within_v2",
                           help="Removes nationwide swings so each industry is compared with the others in the same year.")
    tables = {o: combo_table(w, o, within) for o in outs}
    if all(t.empty for t in tables.values()):
        st.warning("Not enough data for this test yet.")
        return

    # 1. The answer in one view
    section("Every pair at a glance", "Each cell shows how much more the problem rose next year when both signals "
            "were concerning, compared with the stronger signal alone.")
    pairs = []
    for t in tables.values():
        for _, r in t.iterrows():
            if (r["a"], r["b"]) not in [(x, y) for x, y, _ in pairs]:
                pairs.append((r["a"], r["b"], r["Signal pair"]))
    best_extra = {}
    for a_, b_, name in pairs:
        vals = [t.set_index("Signal pair").loc[name, "Extra from combining"] for t in tables.values()
                if not t.empty and name in set(t["Signal pair"])]
        best_extra[name] = max(vals) if vals else -9
    pairs.sort(key=lambda x: -best_extra[x[2]])
    rows = []
    for a_, b_, name in pairs:
        cells = [f"<b>{name}</b>"]
        for o in outs:
            t = tables[o]
            if t.empty or name not in set(t["Signal pair"]):
                cells.append("<span class='note'>Related measure</span>")
                continue
            r = t.set_index("Signal pair").loc[name]
            cells.append(f"<b>{r['Extra from combining']:+.2f}</b> &nbsp;{pill(r['Verdict'], VERDICT_TONE[r['Verdict']])}"
                         f"<br><span class='note'>{r['Years agreeing']} of {r['Years tested']} years agree"
                         f" · {chance_text(r['Chance'])} chance</span>")
        rows.append(cells)
    html(table_html(["Signal pair"] + [f"Next year: {label(o)}" for o in outs], rows,
                    widths=["28%"] + [f"{72 / len(outs):.0f}%"] * len(outs)))
    findings = []
    for o, t in tables.items():
        for _, r in t[t["Verdict"].isin(["Usable lead", "Promising"])].iterrows():
            findings.append((r["Extra from combining"], describe_combo(r, o)))
    findings.sort(key=lambda x: -x[0])
    if findings:
        text = f"Combining signals adds some warning. The clearest case: {findings[0][1]}."
        if len(findings) > 1:
            text += f" Also: {findings[1][1]}."
    else:
        allrows = pd.concat([t.assign(o=o) for o, t in tables.items() if not t.empty])
        top = allrows.sort_values("Extra from combining", ascending=False).iloc[0]
        text = (f"No signal pair adds reliable warning beyond single signals at industry level. The largest extra came "
                f"from <b>{top['Signal pair']}</b> for {label(top['o']).lower()} ({top['Extra from combining']:+.2f}), "
                f"but it did not pass the consistency and chance checks.")
    callout(text)
    html("<p class='note'><b>How to read it.</b> The number is the extra rise next year when both signals were "
         "concerning, beyond the stronger signal alone (percentage points for new in job and time off, days for sick "
         "days). <b>Promising</b>: positive in at least 70% of years, under 10% chance of a fluke, and at least 10 "
         "industry years with both. <b>Usable lead</b>: the same with under 5% chance. Pairs of closely related "
         "measures (for example time off and sick days) are left out, because they are really one signal.</p>")

    # 2. Look closer at one problem
    html("<hr class='rule'>")
    section("Look closer at one problem")
    outcome = st.radio("Problem to watch next year", outs, format_func=label, horizontal=True, key="combo_outcome")
    ct = tables[outcome]
    if ct.empty:
        st.info("No pairs to test for this problem.")
        return
    cs = ct.sort_values("Extra from combining")
    colours = [ORANGE if v == "Usable lead" else (BLUE if v == "Promising" else BENCH) for v in cs["Verdict"]]
    fig = go.Figure(go.Bar(
        x=cs["Extra from combining"], y=cs["Signal pair"], orientation="h", marker=dict(color=colours, cornerradius=4),
        customdata=np.stack([cs["Both concerning"], cs["Best single signal"], cs["Verdict"]], axis=1),
        hovertemplate="%{y}<br>Both concerning: %{customdata[0]:+.2f}<br>Stronger signal alone: %{customdata[1]:+.2f}"
                      "<br>%{customdata[2]}<extra></extra>"))
    unit = OUTCOME_UNIT.get(outcome, "")
    fig = base_layout(fig, f"Extra rise in {label(outcome).lower()} next year from combining signals ({unit})",
                      height=90 + 46 * len(cs))
    for x, yname, a, n, pch in zip(cs["Extra from combining"], cs["Signal pair"], cs["Years agreeing"],
                                   cs["Years tested"], cs["Chance"]):
        fig.add_annotation(x=max(x, 0), y=yname, xanchor="left", xshift=6, showarrow=False,
                           text=f"{x:+.2f}  ·  {a} of {n} yrs  ·  {chance_text(pch)} chance",
                           font=dict(color=INK, size=11))
    fig.update_layout(hovermode="closest", showlegend=False, margin=dict(l=10, r=230, t=50, b=10))
    fig.update_xaxes(dtick=None, showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor=BENCH,
                     title=dict(text="Below 0 = the pair warns less than the stronger signal alone", font=dict(color=MUTED, size=11)))
    st.plotly_chart(fig, use_container_width=True)
    html("<p class='note'>Blue: promising. Orange: usable lead. Grey: not reliable. Hover over a bar to see the rise "
         "when both were concerning and when only the stronger signal was.</p>")
    show_table(ct[["Signal pair", "Both concerning", "Best single signal", "Extra from combining", "Years agreeing",
                   "Years tested", "Chance", "Verdict", "Industry years with both"]], "Show all pairs")

    # 3. Explore one pair
    html("<hr class='rule'>")
    section("Explore one pair", "Each dot is one industry in the chosen year. The dotted lines mark the middle "
            "industry. Only industries where both signals are concerning are labelled; hover for the rest.")
    pick = st.selectbox("Signal pair", ct["Signal pair"].tolist())
    row = ct[ct["Signal pair"] == pick].iloc[0]
    xs, ys = row["a"], row["b"]
    d0 = w.dropna(subset=[xs, ys]).copy()
    d0["A"], d0["B"] = risk_flag(d0, xs), risk_flag(d0, ys)
    years = sorted(d0["year"].unique())
    year = st.select_slider("Year", options=years, value=years[-1], key="combo_year")
    d = d0[d0["year"] == year]
    groups = [("Both concerning", d["A"] & d["B"], ORANGE, "diamond", True),
              (f"Only {label(xs).lower()}", d["A"] & ~d["B"], BLUE, "circle", False),
              (f"Only {label(ys).lower()}", ~d["A"] & d["B"], VIOLET, "square", False),
              ("Neither", ~d["A"] & ~d["B"], BENCH, "circle-open", False)]
    fig = go.Figure()
    for name, mask, colour, symbol, labelled in groups:
        part = d[mask]
        fig.add_trace(go.Scatter(
            x=part[xs], y=part[ys], mode="markers+text" if labelled else "markers", name=name,
            text=part["industry_naics"], textposition="top center", textfont=dict(size=11, color=INK),
            marker=dict(size=13 if labelled else 11, color=colour, symbol=symbol,
                        line=dict(color="white" if "open" not in symbol else colour, width=2)),
            hovertemplate="%{text}<br>" + label(xs) + ": %{x:.1f}<br>" + label(ys) + ": %{y:.1f}<extra></extra>"))
    fig.add_vline(x=d[xs].median(), line=dict(color=BENCH, dash="dot", width=1))
    fig.add_hline(y=d[ys].median(), line=dict(color=BENCH, dash="dot", width=1))
    fig = base_layout(fig, f"{label(xs)} vs {label(ys)}, {year}", height=540)
    fig.update_layout(hovermode="closest", margin=dict(l=40, r=120, t=60, b=10))
    fig.update_traces(cliponaxis=False)
    fig.update_xaxes(dtick=None, title=dict(text=SIGNALS[xs][1], font=dict(color=MUTED, size=11)))
    fig.update_yaxes(title=dict(text=SIGNALS[ys][1], font=dict(color=MUTED, size=11)))
    st.plotly_chart(fig, use_container_width=True)
    html("<p class='note'>This is a pattern in national industry data, not proof of cause.</p>")


def page_public():
    page_header("Applying the signals", "The public sector",
                "We ran the diagnostic on one sector, the way a client would use it: where the signals stand, whether "
                "the leading signal showed up first, and whether how employees feel moves with their workplace "
                "conditions. Public administration is the closest match to government employers in the data.")
    PA = "Public administration"
    bottom = []

    # Step 1. Scorecard
    w = industry_panel(df) if has_industry else pd.DataFrame()
    if not w.empty and PA in set(w["industry_naics"]):
        section("1. Where public administration stands",
                "The scorecard from page 1, for this one sector. Each cell shows its third and its rank among the "
                "industries that year (1st = most concerning).")
        badge = {"High": ("▲ High", "warn"), "Medium": ("● Medium", "none"), "Low": ("▽ Low", "good")}
        rows, latest, highs = [], None, {}
        for yr in sorted(w["year"].unique(), reverse=True):
            cur, fp, lvl, fam_used = score_levels(w, yr)
            if PA not in fp.index:
                continue
            cells = []
            for n in fam_used:
                if pd.isna(fp.loc[PA, n]):
                    cells.append("<span class='note'>n/a</span>")
                    continue
                rank = fp[n].rank(ascending=False, method="min")[PA]
                t, tone = badge[str(lvl.loc[PA, n])]
                cells.append(f"{pill(t, tone)} <span class='note'>{ordinal(rank)} of {fp[n].notna().sum()}</span>")
            rows.append([f"<b>{yr}</b>"] + cells)
            if len(rows) <= 6:
                for nm in fam_used:
                    highs.setdefault(nm, [0, 0])
                    highs[nm][1] += 1
                    highs[nm][0] += str(lvl.loc[PA, nm]) == "High"
            if latest is None:
                latest = (yr, [n for n in fam_used if str(lvl.loc[PA, n]) == "High"],
                          [n for n in fam_used if str(lvl.loc[PA, n]) == "Low"])
        html(table_html(["Year"] + fam_used, rows[:6], widths=["16%"] + [f"{84 // max(len(fam_used), 1)}%"] * len(fam_used)))
        if latest:
            yr, hi, lo = latest
            if hi:
                txt = (f"In {yr}, public administration was in the most concerning third for <b>{' and '.join(hi).lower()}</b>"
                       + (f", and in the least concerning third for {' and '.join(lo).lower()}." if lo else "."))
            else:
                txt = f"In {yr}, public administration was not in the most concerning third on any area."
            steady = [f"{nm.lower()} in {h} of {t} years" for nm, (h, t) in highs.items() if t and h / t >= 0.6]
            if steady:
                txt += " Over the years shown, it was in the most concerning third for " + " and ".join(steady) + "."
                if any(h == t for h, t in highs.values() if t):
                    txt += (" When a sector is high every year, the level alone says little. What matters is whether it "
                            "is getting worse than its own normal.")
            callout(txt, "Key finding")
            bottom.append(txt.replace("<b>", "").replace("</b>", ""))

    # Step 2. Did the leading signal show up first?
    tgt = "next_short_tenure_share_within"
    if not w.empty and "family_days" in w and tgt in w:
        pa = w.assign(fam_pct=w.groupby("year")["family_days"].rank(pct=True))
        pa = pa[(pa["industry_naics"] == PA)].dropna(subset=["fam_pct", tgt]).sort_values("year")
        if len(pa) >= 4:
            html("<hr class='rule'>")
            lt = lead_table(w, "short_tenure_share", True)
            fam = lt[lt["construct"] == "family_days"]
            verdict = fam["Verdict"].iloc[0] if not fam.empty else ""
            phrase = {"Usable lead": "a usable lead", "Promising": "a promising lead",
                      "Not reliable": "not a reliable lead"}.get(verdict, "tested as a lead")
            section("2. Did the leading signal show up first?",
                    f"On page 1, family days was {phrase} for the "
                    "share of staff new in their job the next year. Here we check whether that pattern held in public "
                    "administration.")
            above = pa["fam_pct"] > 0.5
            own_avg = pa["family_days"].mean()
            above_own = pa["family_days"] > own_avg
            rose = pa[tgt] > 0
            n = len(pa)
            match_ind = int(((above & rose) | (~above & ~rose)).sum())
            match_own = int(((above_own & rose) | (~above_own & ~rose)).sum())
            c1, c2 = st.columns(2)
            f1 = go.Figure(go.Scatter(x=pa["year"], y=pa["family_days"], mode="lines+markers",
                                      line=dict(color=BLUE, width=2),
                                      marker=dict(size=8, color=BLUE, line=dict(color="white", width=2)),
                                      hovertemplate="%{x}: %{y:.1f} days<extra></extra>"))
            f1.add_hline(y=own_avg, line=dict(color=BENCH, dash="dot", width=1))
            f1.add_annotation(x=1, xref="paper", y=own_avg, text=f"Its own average ({own_avg:.1f})", showarrow=False,
                              yshift=-12, xanchor="right", font=dict(color=MUTED, size=11), bgcolor="white")
            lo_, hi_ = pa["family_days"].min(), pa["family_days"].max()
            pad = max((hi_ - lo_) * 0.4, 0.3)
            f1 = base_layout(f1, "Family days per worker, public administration", "days per year", 340,
                             [max(lo_ - pad, 0), hi_ + pad])
            f1.update_layout(showlegend=False)
            c1.plotly_chart(f1, use_container_width=True)
            f2 = go.Figure(go.Bar(x=pa["year"], y=pa[tgt],
                                  marker=dict(color=[ORANGE if a else BENCH for a in above_own], cornerradius=4),
                                  text=[f"{v:+.1f}".replace("-", "−") for v in pa[tgt]], textposition="outside",
                                  cliponaxis=False, textfont=dict(color=INK, size=11),
                                  hovertemplate="From %{x} to the next year: %{y:+.1f} pts<extra></extra>"))
            f2.add_hline(y=0, line=dict(color=BENCH, width=1))
            f2 = base_layout(f2, "Change in staff new in their job the next year", "pts vs the average industry", 340)
            f2.update_layout(showlegend=False, hovermode="closest")
            c2.plotly_chart(f2, use_container_width=True)
            html("<p class='note'>Orange bars: years when family days were above public administration's own average, "
                 "so the signal pointed to a bigger rise the next year. Grey bars: years below its own average.</p>")
            n_above = int(above.sum())
            if n_above in (0, n) or n_above / n >= 0.85:
                txt = (f"Compared with other industries, public administration's family days were above the middle in "
                       f"<b>{n_above} of {n} years</b>, so the industry comparison was always on and cannot tell good "
                       f"years from bad ones. Compared with its <b>own average</b>, the signal pointed the right way in "
                       f"<b>{match_own} of {n} years</b>.")
            else:
                txt = (f"Compared with other industries, the signal pointed the right way in <b>{match_ind} of {n} years</b>. "
                       f"Compared with its <b>own average</b>, it pointed the right way in <b>{match_own} of {n} years</b>.")
            share = match_own / n
            if share >= 0.7:
                txt += (" Comparing a sector with its own past works better here, which is why page 6 recommends "
                        "tracking each team against its own history. With only a few years, this is an illustration, "
                        "not proof.")
            elif share > 0.35:
                txt += (" That is close to a coin flip, so in this sector the signal is not dependable on its own, "
                        "which fits a lead that is promising at best.")
            else:
                txt += (f" In the other {n - match_own} years it pointed the wrong way, so family days did not warn of "
                        "rising new hires in this sector. A lead found across industries does not always hold inside "
                        "one of them, which is why it needs testing at team level before anyone relies on it.")
            callout(txt, "Key finding")
            bottom.append(txt.replace("<b>", "").replace("</b>", ""))

    # Step 3. Feelings vs conditions, by department
    ps = df[df["source_id"] == "PSES"]
    if not ps.empty:
        html("<hr class='rule'>")
        section("3. Does how people feel move with workplace conditions?",
                "From the Public Service Employee Survey, about 70 federal departments. If intent to leave is a real "
                "warning, departments with worse workplace ratings should have higher intent to leave, and where "
                "ratings fell the most, intent should rise the most.")
        tot = ps[ps["subgroup"] == "Public service"]
        it = tot[tot["construct"] == "pses_intent_to_leave"].sort_values("year")
        if len(it) >= 2:
            first, last = it.iloc[0], it.iloc[-1]
            peak = it.loc[it["raw_value"].idxmax()]
            msg = (f"Intent to leave across the federal public service went from <b>{first['raw_value']:.0f}%</b> in "
                   f"{first['year']} to <b>{last['raw_value']:.0f}%</b> in {last['year']}, peaking at "
                   f"{peak['raw_value']:.0f}% in {peak['year']}.")
            falls, steady = [], []
            for c in ["pses_work_life", "pses_recognition", "pses_tools", "pses_workload"]:
                s = tot[tot["construct"] == c].sort_values("year")
                if len(s) >= 2 and s["year"].iloc[-1] == last["year"]:
                    ch = s["raw_value"].iloc[-1] - s["raw_value"].iloc[-2]
                    name = label(c).lower()
                    if ch <= -3:
                        falls.append(f"{name} (down {abs(ch):.0f} points)")
                    elif abs(ch) < 2:
                        steady.append(name)
            if falls:
                msg += (f" In {last['year']}, ratings fell for " + ", ".join(falls[:-1])
                        + (" and " if len(falls) > 1 else "") + falls[-1]
                        + (f", while {' and '.join(steady)} held steady." if steady else "."))
            callout(msg, "Context")
        c1, c2 = st.columns(2)
        if not it.empty:
            c1.plotly_chart(line_chart([("Federal public service", it, ORANGE)], "Intent to leave their position (%)",
                                       "%", yrange=[0, max(60, it["raw_value"].max() + 10)], fmt=".0f"),
                            use_container_width=True)
        work = [(label(c), tot[tot["construct"] == c].sort_values("year"), col)
                for c, col in [("pses_workload", BLUE), ("pses_recognition", VIOLET), ("pses_work_life", BENCH)]
                if not tot[tot["construct"] == c].empty]
        if work:
            c2.plotly_chart(line_chart(work, "Positive about workplace conditions (%)", "%", yrange=[0, 100], fmt=".0f"),
                            use_container_width=True)
        dep = ps[ps["subgroup"] != "Public service"].pivot_table(index="subgroup", columns=["construct", "year"],
                                                                  values="raw_value")
        iy = sorted(ps.loc[ps["construct"] == "pses_intent_to_leave", "year"].unique())
        if len(iy) >= 2 and ("pses_intent_to_leave", iy[-1]) in dep and ("pses_intent_to_leave", iy[-2]) in dep:
            y1, y0 = iy[-1], iy[-2]
            intent1 = dep[("pses_intent_to_leave", y1)]
            d_int = intent1 - dep[("pses_intent_to_leave", y0)]
            res = []
            for c in ["pses_work_life", "pses_recognition", "pses_workload", "pses_tools"]:
                if (c, y1) not in dep:
                    continue
                lv_ = dept_link(dep[(c, y1)], intent1)
                ch_ = dept_link(dep[(c, y1)] - dep[(c, y0)], d_int) if (c, y0) in dep else None
                res.append((c, lv_, ch_))
            def cell(x):
                if x is None:
                    return "<span class='note'>n/a</span>"
                v, tone = link_verdict(x[0], x[1])
                num = f"{x[0]:+.2f}".replace("-", "−")
                return f"{pill(v, tone)}<br><span class='note'>{num} · {x[2]} departments · {chance_text(x[1])} chance</span>"
            html(f"<p class='sub' style='margin-top:1.2rem'><b>Link with intent to leave, by department</b></p>")
            html(table_html(["Workplace rating", f"Same year ({y1} levels)", f"Change, {y0} to {y1}"],
                            [[f"<b>{label(c)}</b>", cell(a), cell(b_)] for c, a, b_ in res],
                            widths=["30%", "35%", "35%"]))
            html("<p class='note'><b>How to read it.</b> The number runs from −1 to +1. A minus sign is the expected "
                 "direction: lower ratings go with more intent to leave. <b>Clear link</b>: −0.3 or stronger and under "
                 "5% chance of a fluke. <b>Weak link</b>: −0.1 to −0.3 and under 10% chance. <b>Chance</b>: how often a "
                 "link this strong appears when departments are shuffled at random.</p>")
            chg = [(c, b_) for c, a, b_ in res if b_ is not None]
            lvl_ok = [(c, a) for c, a, b_ in res if a is not None]
            if chg:
                c_best, (r_b, p_b, n_b, d_b) = min(chg, key=lambda t: t[1][0])
                fig = go.Figure(go.Scatter(
                    x=d_b.iloc[:, 0], y=d_b.iloc[:, 1], mode="markers", text=d_b.index,
                    marker=dict(size=9, color=BLUE, opacity=0.85, line=dict(color="white", width=1.5)),
                    hovertemplate="%{text}<br>Rating change: %{x:+.0f} pts<br>Intent change: %{y:+.0f} pts<extra></extra>"))
                fig.add_hline(y=0, line=dict(color=BENCH, width=1))
                fig.add_vline(x=0, line=dict(color=BENCH, width=1))
                fig = base_layout(fig, f"Change from {y0} to {y1}, one dot per department", "Change in intent to leave (pts)", 420)
                fig.update_layout(hovermode="closest", showlegend=False)
                fig.update_xaxes(dtick=None, showgrid=True, gridcolor=GRID,
                                 title=dict(text=f"Change in {label(c_best).lower()} rating (pts)", font=dict(color=MUTED, size=11)))
                st.plotly_chart(fig, use_container_width=True)
                html("<p class='note'>Top left: departments where the rating fell and intent to leave rose. "
                     "Hover over a dot to see the department.</p>")
            parts = []
            if lvl_ok:
                c_l, (r_l, p_l, n_l, _) = min(lvl_ok, key=lambda t: t[1][0])
                v_l, _ = link_verdict(r_l, p_l)
                if v_l in ("Clear link", "Weak link"):
                    parts.append(f"In {y1}, departments with lower <b>{label(c_l).lower()}</b> ratings had higher intent to "
                                 f"leave ({v_l.lower()}, {r_l:+.2f}, {chance_text(p_l)} chance).".replace("-0", "−0") + "")
                else:
                    parts.append(f"In {y1}, no workplace rating lined up clearly with intent to leave across departments.")
            if chg:
                v_b, _ = link_verdict(r_b, p_b)
                if v_b in ("Clear link", "Weak link"):
                    parts.append(f"Where <b>{label(c_best).lower()}</b> fell the most from {y0} to {y1}, intent to leave "
                                 f"rose the most ({v_b.lower()}, {r_b:+.2f}, {chance_text(p_b)} chance).".replace("-0", "−0") + "")
                else:
                    parts.append(f"Changes in ratings from {y0} to {y1} did not line up clearly with changes in intent to "
                                 "leave, so the year to year movement is mostly noise at department level.")
            if chg:
                neg = sum(1 for _, x in chg if x[0] < 0 and x[1] < 0.10)
                if neg == len(chg) and len(chg) > 1:
                    parts.append(f"All {len(chg)} ratings pointed the expected way from {y0} to {y1}: where a rating fell, "
                                 "intent to leave tended to rise.")
                elif neg > 1:
                    parts.append(f"{neg} of {len(chg)} ratings pointed the expected way from {y0} to {y1}.")
            if parts:
                callout(" ".join(parts), "Key finding")
                bottom.append(" ".join(p.replace("<b>", "").replace("</b>", "") for p in parts))
            html("<p class='note'>This shows the two move together. It does not show that one causes the other, and "
                 "intent to leave is what people say, not who actually left.</p>")
    else:
        callout("The Public Service Employee Survey (intent to leave, workload, recognition by department) is not loaded "
                "yet. Put the PSES results CSV in raw/new_downloads and rerun the pipeline.", "Coming next", "warn")

    # Step 4. Bottom line
    if bottom:
        html("<hr class='rule'>")
        section("4. What this sector tells us")
        callout("<ol style='margin:.2rem 0 0;padding-left:1.2rem'>" +
                "".join(f"<li style='margin-bottom:.35rem'>{t}</li>" for t in bottom) +
                "<li>To move from describing to predicting, the next step is actual departures by department, so intent "
                "to leave and absence can be tested against who really left (see page 6).</li></ol>", "Bottom line")

    # Supporting charts
    html("<hr class='rule'>")
    with st.expander("Supporting charts: public sector trends"):
        if not ps.empty:
            dep = ps[(ps["construct"] == "pses_intent_to_leave") & (ps["subgroup"] != "Public service")]
            if not dep.empty:
                yrs = sorted(dep["year"].unique())
                latest = yrs[-1]
                cur = dep[dep["year"] == latest].set_index("subgroup")["raw_value"]
                prev = dep[dep["year"] == yrs[-2]].set_index("subgroup")["raw_value"] if len(yrs) > 1 else pd.Series(dtype=float)
                top = cur.sort_values(ascending=False).head(10)
                def change(d, v):
                    if d not in prev.index:
                        return "<span class='note'>n/a</span>"
                    ch = round(v - prev[d])
                    return "No change" if ch == 0 else f"{ch:+d} pt{'s' if abs(ch) != 1 else ''}".replace("-", "−")
                rows = [[f"<b>{d}</b>", f"{v:.0f}%", change(d, v)] for d, v in top.items()]
                html(f"<p class='sub' style='margin-top:1rem'><b>Departments with the highest intent to leave, {latest}</b>"
                     f" ({len(cur)} departments)</p>")
                html(table_html(["Department", "Intent to leave", f"Change since {yrs[-2] if len(yrs) > 1 else ''}"], rows,
                                numeric=(1, 2), widths=["64%", "18%", "18%"]))
            html("<p class='note'>Intent to leave includes moves within the public service, such as promotions, not only "
                 "leaving government. It is what people say, not what they do.</p>")
        sub_section("Government vs private companies")

        c1, c2 = st.columns(2)
        if "absence_rate" in loaded:
            c1.plotly_chart(line_chart([
                ("Government", series("absence_rate", subgroup="Public sector | All genders"), BLUE),
                ("Private companies", series("absence_rate", subgroup="Private sector | All genders"), BENCH)],
                "Share of full time employees off work in a typical week", "%", yrange=[0, 14]), use_container_width=True)
        if "employment" in loaded:
            emp = df[(df["construct"] == "employment") & df["subgroup"].str.contains("sector")]
            lines = []
            for sg, colour, name in [("Public sector employees", BLUE, "Government"), ("Private sector employees", BENCH, "Private companies")]:
                e = emp[emp["subgroup"] == sg].sort_values("year").copy()
                if not e.empty:
                    base = e[e["year"] == 2019]["raw_value"]
                    e["raw_value"] = e["raw_value"] / (base.iloc[0] if len(base) else e["raw_value"].iloc[0]) * 100
                    lines.append((name, e, colour))
            c2.plotly_chart(line_chart(lines, "Number of employees (2019 = 100)", "index"), use_container_width=True)

        lv = df[(df["industry_naics"] == "Public administration") & df["subgroup"].str.endswith("administration")]
        if not lv.empty:
            sub_section("Federal, provincial and local administration",
                    "Federal administration is the closest public match to the federal public service.")
            ab = lv[lv["construct"] == "absence_rate"]
            if not ab.empty:
                yr = ab["year"].max()
                cur = ab[ab["year"] == yr].set_index("subgroup")["raw_value"]
                fed = ab[ab["subgroup"] == "Federal administration"].sort_values("year")
                if "Federal administration" in cur.index and cur.idxmax() == "Federal administration" and len(fed) > 1:
                    low = fed.loc[fed["year"] >= 2020].nsmallest(1, "raw_value").iloc[0]
                    others = cur.drop("Federal administration")
                    callout(f"Federal administration had the highest share of full time workers off in a typical week in {yr}: "
                            f"<b>{cur['Federal administration']:.1f}%</b>, against {others.max():.1f}% or less at other levels. "
                            f"It has risen every year since {low['year']} ({low['raw_value']:.1f}%)."
                            if (fed[fed["year"] >= low["year"]]["raw_value"].diff().dropna() > 0).all() else
                            f"Federal administration had the highest share of full time workers off in a typical week in {yr}: "
                            f"<b>{cur['Federal administration']:.1f}%</b>, against {others.max():.1f}% or less at other levels.",
                            "Key finding")
            c1, c2 = st.columns(2)
            levels = [("Federal administration", ORANGE), ("Provincial administration", BLUE),
                      ("Local and other administration", VIOLET)]
            for col, construct, title, unit in [(c1, "illness_days", "Sick days per worker per year", "days"),
                                                (c2, "absence_rate", "Share off work in a typical week", "%")]:
                col.plotly_chart(line_chart([(name.replace(" and other", ""), lv[(lv["construct"] == construct) & (lv["subgroup"] == name)].sort_values("year"), c)
                                             for name, c in levels], title, unit, height=340), use_container_width=True)

        if "illness_days" in loaded:
            sub_section("Sick days by gender", "Days lost to own illness per full time worker per year.")
            c1, c2 = st.columns(2)
            for col, g in [(c1, "Men"), (c2, "Women")]:
                col.plotly_chart(line_chart([
                    ("Government", series("illness_days", subgroup=f"Public sector | {g}"), BLUE),
                    ("Private companies", series("illness_days", subgroup=f"Private sector | {g}"), BENCH)],
                    g, "days", yrange=[0, 18], height=320), use_container_width=True)

        prov = df[(df["industry_naics"] == "Public administration") & (df["province_state"] != "")
                  & (df["construct"] == "short_tenure_share")]
        if prov["province_state"].nunique() > 3:
            sub_section("Government administration by province",
                    "Share of workers in their first year of the job. Ontario and Quebec (orange) include the National Capital Region.")
            years = sorted(prov["year"].unique())
            y = st.select_slider("Year", options=years, value=2022 if 2022 in years else years[-1], key="prov_year")
            p = prov[prov["year"] == y].sort_values("raw_value")
            st.plotly_chart(bar_chart(p["province_state"].tolist(), p["raw_value"].tolist(),
                                      f"Workers in their first year of the job, {y} (%)", highlight=("Ontario", "Quebec"),
                                      height=380), use_container_width=True)

        if "dissatisfied_leaver_share" in loaded:
            sub_section("Unhappy quitting by age", "All industries. Share of people who left a job in the past year because they were dissatisfied.")
            d = df[df["construct"] == "dissatisfied_leaver_share"]
            lines = [(name, d[d["subgroup"] == sg].sort_values("year"), c)
                     for name, sg, c in [("Age 25 to 54", "25 to 54 years", ORANGE),
                                         ("Age 15 to 24", "15 to 24 years", BLUE),
                                         ("Age 55 and over", "55 years and over", BENCH)]]
            st.plotly_chart(line_chart(lines, "Left because they were dissatisfied (% of all job leavers)",
                                       "%", yrange=[0, 25]), use_container_width=True)


def page_confidence():
    page_header("Question 3 of 4", "What can we confidently say?",
                "The client asked us to separate interesting observations from findings the evidence supports, "
                "and to challenge assumptions rather than confirm them. Every assumption below was tested against "
                "the data.")

    # Live results from the leading signal and combination tests
    lead, combo = {}, {}
    if has_industry:
        w = industry_panel(df)
        for o in [o for o in OUTCOMES if f"next_{o}" in w]:
            lead[o] = lead_table(w, o, True)
            combo[o] = combo_table(w, o, True)

    def lead_row(construct, outcome):
        t = lead.get(outcome)
        if t is None or t.empty or construct not in set(t["construct"]):
            return None
        return t.set_index("construct").loc[construct]

    it = df[(df["construct"] == "pses_intent_to_leave") & (df["subgroup"] == "Public service")].sort_values("year")
    if len(it) >= 2:
        pk = it.loc[it["raw_value"].idxmax()]
        intent_text = (f"Federal intent to leave went from {it.iloc[0]['raw_value']:.0f}% ({it.iloc[0]['year']}) to a peak of "
                       f"{pk['raw_value']:.0f}% ({pk['year']})"
                       + (f", and was still {it.iloc[-1]['raw_value']:.0f}% in {it.iloc[-1]['year']}"
                          if it.iloc[-1]['year'] != pk['year'] else "")
                       + f". Over the same years, unhappy quitting across Canada only "
                       f"returned to its 2019 level, and job switching mostly tracked hiring.")
    else:
        intent_text = ("Unhappy quitting across Canada only returned to its 2019 level, and job switching mostly tracked "
                       "hiring. Intent to leave from the employee survey is not loaded yet.")
    tests = [
        ("If more people say they intend to leave, more people are leaving.", intent_text,
         "✕ Likely not supported", "warn"),
        ("More people new in their job means more people are quitting.",
         "Public sector jobs grew about 22% from 2019 to 2025, so many new faces fill new positions, not replacements.",
         "✕ Not supported on its own", "warn"),
        ("The public sector takes more sick days because it employs more women.",
         "Men in government also kept about 2 extra sick days a year (9.4 in 2019 to 11.4 in 2024). "
         "Private sector men returned to 2019 levels.", "✕ Not supported", "warn"),
        ("The 2022 rise in time off was a government problem.",
         "Private companies rose too (7.4% to 8.4%), but only government stayed high afterwards.", "◐ Partly supported", "mid"),
    ]

    if lead:
        # Single signals as early warnings
        good = [(o, r) for o, t in lead.items() for _, r in t.iterrows() if r["Verdict"] in ("Usable lead", "Promising")]
        n_tests = sum(int((t["Verdict"] != "Related measure").sum()) for t in lead.values())
        usable = [g for g in good if g[1]["Verdict"] == "Usable lead"]
        tests.append(("Absence and job churn give reliable advance warning of next year's problems.",
                      f"{len(usable)} of {n_tests} signal tests {'was a usable lead' if len(usable) == 1 else 'were usable leads'} "
                      f"and {len(good) - len(usable)} {'was' if len(good) - len(usable) == 1 else 'were'} promising. "
                      f"No single signal is strong enough to rely on alone at industry level.",
                      "✕ Not supported" if not usable else "◐ Partly supported", "warn" if not usable else "mid"))

        # Hiring growth
        hg = [r for r in (lead_row("employment_growth", "absence_rate"), lead_row("employment_growth", "illness_days"))
              if r is not None]
        if hg:
            ok = any(r["Verdict"] in ("Usable lead", "Promising") for r in hg)
            vals = ", ".join(f"{r['Link with next year change']:+.2f} ({chance_text(r['Chance'])} chance)" for r in hg)
            tests.append(("Fast hiring growth leads to more absence the next year.",
                          (f"Faster growing industries saw slightly more time off and sick days the next year ({vals}), "
                           if all(r["Link with next year change"] > 0 for r in hg) else
                           f"Links between hiring growth and next year's time off and sick days were mixed ({vals}), ") +
                          f"and the link {'held up' if ok else 'could easily be chance'}.",
                          "◐ Promising" if ok else "✕ Not supported once tested for chance", "mid" if ok else "warn"))

        # Outside opportunity
        vo = [r for r in (lead_row("vacancy_rate", o) for o in lead) if r is not None]
        if vo:
            ok = any(r["Verdict"] in ("Usable lead", "Promising") for r in vo)
            strongest = max(vo, key=lambda r: abs(r["Link with next year change"]))
            tests.append(("A hot job market, with more openings to move to, makes workplace problems worse.",
                          f"Job openings showed no reliable link with next year's problems. The strongest was "
                          f"{strongest['Link with next year change']:+.2f}, where a minus sign means a smaller rise, "
                          f"the opposite of the assumption.",
                          "◐ Promising" if ok else "✕ Not supported", "mid" if ok else "warn"))

        # Combinations
        allc = pd.concat([t for t in combo.values() if not t.empty]) if any(not t.empty for t in combo.values()) else pd.DataFrame()
        if not allc.empty:
            passed = int(allc["Verdict"].isin(["Usable lead", "Promising"]).sum())
            neg = int((allc["Extra from combining"] < 0).sum())
            tests.append(("Two concerning signals together warn more than either one alone.",
                          f"{passed} of {len(allc)} signal pair tests added reliable warning. In {neg} of {len(allc)}, "
                          f"the pair warned less than the stronger signal alone. Industry averages may hide the "
                          f"team level combinations seen inside organizations.",
                          "◐ Promising" if passed else "✕ Not supported at industry level", "mid" if passed else "warn"))

        # Family pressure
        fd = lead_row("family_days", "short_tenure_share")
        if fd is not None:
            ok = fd["Verdict"] in ("Usable lead", "Promising")
            tests.append(("Family pressures show up as absence before people leave.",
                          f"Industries losing more days to family responsibilities saw more staff new in their job the "
                          f"next year ({fd['Link with next year change']:+.2f}, same direction in {fd['Years agreeing']} "
                          f"of {fd['Years tested']} years, {chance_text(fd['Chance'])} chance of a fluke).",
                          "✓ Promising lead" if ok else "✕ Not supported", "good" if ok else "warn"))

    # Scorecard
    kinds = {"good": 0, "mid": 0, "warn": 0}
    for *_, tone in tests:
        kinds[tone] = kinds.get(tone, 0) + 1
    html("<div class='grid g3'>"
         f"<div class='card tint'><div class='big good'>{kinds['good']}</div><p>Promising leads worth testing further</p></div>"
         f"<div class='card tint'><div class='big mid'>{kinds['mid']}</div><p>Partly supported or mixed</p></div>"
         f"<div class='card tint'><div class='big warn'>{kinds['warn']}</div><p>Assumptions not supported by the data</p></div>"
         "</div>")

    section("Assumptions we tested", "Sorted with promising leads first, then partly supported, then assumptions "
            "the data did not support.")
    order = {"good": 0, "mid": 1, "warn": 2, "none": 3}
    tests = sorted(tests, key=lambda t: order.get(t[3], 9))
    rows = [[f"<b>{i + 1}.</b>", f"<b>{a}</b>", f, pill(v, t)] for i, (a, f, v, t) in enumerate(tests)]
    html(table_html(["", "Assumption", "What the data shows", "Verdict"], rows, widths=["4%", "30%", "46%", "20%"]))
    html("<p class='note'>Results drawn from the Leading signals and Signal combinations tests are calculated live, "
         "comparing industries within the same year. Sources: Statistics Canada, Labour Force Survey and Job Vacancy "
         "and Wage Survey.</p>")

    section("How strong is the evidence?")
    n_lead_ok = sum(int(t["Verdict"].isin(["Usable lead", "Promising"]).sum()) for t in lead.values()) if lead else 0
    levels = [
        ("Time off and sick days", "Moderate", "mid", "Clear official pattern over nine years, but by sector or industry, not by organization."),
        ("Changing jobs", "Weak", "warn", "Mixes people who quit with new hires, so it cannot measure leaving on its own."),
        ("Unhappy quitting", "Weak", "warn", "National only, with no industry or sector split."),
        ("Single signals as early warnings", "Weak", "warn",
         f"{n_lead_ok} promising lead{'' if n_lead_ok == 1 else 's'} found; none strong enough to rely on alone."),
        ("Combinations of signals", "Not supported", "warn",
         "No pair added reliable warning at industry level; needs organization level data to test properly."),
        (("Intent to leave", "Moderate", "mid", f"Federal departments across {it['year'].nunique()} survey years, "
          "but it is a feeling, not an action, and federal only.") if len(it) >= 2 else
         ("Intent to leave", "Not loaded", "none", "Planned: the Public Service Employee Survey.")),
        ("Actual departures", "Needs partner data", "none", "No public source tracks who leaves each organization; "
         "this needs employer or HR data partners."),
    ]
    rows = [[f"<b>{n}</b>", pill(l, t), w_] for n, l, t, w_ in levels]
    html(table_html(["Outcome", "Strength", "Why"], rows, widths=["28%", "15%", "57%"]))
    callout("Public data can show <b>where to look</b> and <b>what to ask</b>, and it has already challenged several "
            "common assumptions. It cannot yet predict what will happen inside a specific organization.", "Bottom line")


def page_conditions():
    page_header("New data · Canadian Survey on Working Conditions", "Working conditions across industries",
                "The first national survey of working conditions for all employees, public and private, collected in "
                "2024 and 2025. It fills our biggest gap: how people feel at work outside the federal public service. "
                "With one round so far, it lets us compare groups, not yet test an early warning.")
    c = df[df["source_id"] == "CSWC"]
    if c.empty:
        callout("The Canadian Survey on Working Conditions is not loaded yet. Unzip the public use microdata file into "
                "raw/new_downloads/cswc and rerun the pipeline.", "Coming next", "warn")
        return
    order = [k for k in CSWC_SIGNALS if k in set(c["construct"])]
    allind = c[c["industry_naics"] == "All industries"].pivot_table(index="construct", columns="subgroup", values="raw_value")

    # 1. Public vs private
    section("1. Public and private employees",
            "Share of employees in each group. Weighted with the official survey weights, so each number describes "
            "all employees in Canada, not just the people who answered.")
    if {"Public employees", "Private employees"} <= set(allind.columns):
        t = allind.reindex(order).dropna(subset=["Public employees", "Private employees"])
        t["gap"] = t["Public employees"] - t["Private employees"]
        t = t.reindex(t["gap"].abs().sort_values().index)
        names = [label(k) for k in t.index]
        fig = go.Figure()
        for col, colour in (("Public employees", BLUE), ("Private employees", VIOLET)):
            fig.add_trace(go.Bar(y=names, x=t[col], name=col.replace(" employees", ""), orientation="h",
                                 marker=dict(color=colour, cornerradius=3),
                                 text=[f"{v:.0f}%" for v in t[col]], textposition="outside", cliponaxis=False,
                                 textfont=dict(color=INK, size=11),
                                 hovertemplate="%{y}: %{x:.1f}%<extra>" + col + "</extra>"))
        fig = base_layout(fig, "Public vs private employees, 2024 to 2025", "", 60 + 46 * len(t))
        fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08, hovermode="closest",
                          legend=dict(orientation="h", y=1.04, x=0))
        fig.update_xaxes(range=[0, max(100, float(t[["Public employees", "Private employees"]].max().max()) + 12)],
                         ticksuffix="%", dtick=20, showgrid=True, gridcolor=GRID)
        st.plotly_chart(fig, use_container_width=True)
        top = t.reindex(t["gap"].abs().sort_values(ascending=False).index).head(3)
        bits = [f"{label(k).lower()} ({r['Public employees']:.0f}% public vs {r['Private employees']:.0f}% private)"
                for k, r in top.iterrows()]
        callout("The biggest differences between public and private employees are in " + ", ".join(bits[:-1]) +
                (", and " if len(bits) > 1 else "") + bits[-1] + ".", "Key finding")
        html("<p class='note'>Sorted so the biggest gaps are at the top. Self employed workers are left out so both "
             "groups are employees.</p>")

    # 2. By industry group
    html("<hr class='rule'>")
    section("2. Where working conditions are weakest",
            "The survey reports 8 broad industry groups. For each measure, the two groups with the least favourable "
            "result are flagged.")
    ind = c[c["subgroup"] == "CSWC industry group"].pivot_table(index="industry_naics", columns="construct",
                                                                 values="raw_value")
    def flag_table(cols):
        worst = {}
        for k in cols:
            s = ind[k].dropna()
            asc = SIGNALS[k][2] < 0          # lower is worse for favourable measures
            worst[k] = set(s.sort_values(ascending=asc).index[:2])
        counts = {g: sum(g in worst[k] for k in cols) for g in ind.index}
        rows = []
        for g in sorted(ind.index, key=lambda g: (-counts[g], g)):
            cells = [f"<b>{g}</b>", f"{counts[g]} of {len(cols)}"]
            for k in cols:
                v = ind.loc[g, k]
                if pd.isna(v):
                    cells.append("<span class='note'>n/a</span>")
                elif g in worst[k]:
                    cells.append(pill(f"▲ {v:.0f}%", "warn"))
                else:
                    cells.append(f"{v:.0f}%")
            rows.append(cells)
        return rows, counts
    key = [k for k in ["cswc_job_satisfied", "cswc_wlb_satisfied", "cswc_enough_time", "cswc_unpaid_work",
                       "cswc_health_harm", "cswc_mistreatment"] if k in ind.columns]
    if key:
        rows, counts = flag_table(key)
        html(table_html(["Industry group", "Flags"] + [label(k) for k in key], rows,
                        numeric=tuple(range(1, len(key) + 2)), widths=["24%", "8%"] + [f"{68 // len(key)}%"] * len(key)))
        most = max(counts.values())
        tops = [g for g, n in counts.items() if n == most]
        callout(f"{' and '.join(tops)} {'is' if len(tops) == 1 else 'are'} flagged on the most measures "
                f"({most} of {len(key)}). This is where to start asking questions about working conditions.",
                "Key finding")
        html("<p class='note'>▲ marks the two least favourable groups for that measure. For satisfaction, enough time "
             "and support, a lower share is less favourable; for unpaid work, health harm and mistreatment, a higher "
             "share is.</p>")
        with st.expander("Show all measures"):
            allk = [k for k in order if k in ind.columns]
            rows2, _ = flag_table(allk)
            show = pd.DataFrame([[r[0].replace("<b>", "").replace("</b>", "")] + [ind.loc[r[0].replace("<b>", "").replace("</b>", ""), k] for k in allk] for r in rows2],
                                columns=["Industry group"] + [label(k) for k in allk])
            st.dataframe(show.round(1), hide_index=True, use_container_width=True)

    # 3. Link with behaviour
    lfs = df[(df["subgroup"] == "") & (df["industry_naics"].isin(TO_CSWC8)) & (df["year"].isin([2024, 2025]))]
    emp = lfs[lfs["construct"] == "employment"].groupby("industry_naics")["raw_value"].mean()
    beh = {}
    for k in ("absence_rate", "short_tenure_share"):
        s = lfs[lfs["construct"] == k].groupby("industry_naics")["raw_value"].mean()
        s = s[s.index.isin(emp.index)]
        if len(s) >= 10:
            g = pd.DataFrame({"v": s, "w": emp.reindex(s.index), "grp": s.index.map(TO_CSWC8)})
            beh[k] = g.groupby("grp").apply(lambda x: np.average(x["v"], weights=x["w"]))
    if beh and not ind.empty:
        html("<hr class='rule'>")
        section("3. Do conditions line up with what people do?",
                "Our Labour Force Survey measures (2024 and 2025 average) regrouped into the same 8 industry groups. "
                "Each number runs from −1 to +1: plus means groups with more of the condition also have more time off "
                "or more staff new in their job.")
        rows, best = [], None
        for k in order:
            if k not in ind.columns:
                continue
            cells = [f"<b>{label(k)}</b>"]
            for b_ in ("absence_rate", "short_tenure_share"):
                if b_ not in beh:
                    cells.append("<span class='note'>n/a</span>")
                    continue
                d = pd.concat([ind[k], beh[b_]], axis=1).dropna()
                r = d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank())
                cells.append(f"{r:+.2f}".replace("-", "−"))
                if best is None or abs(r) > abs(best[0]):
                    best = (r, k, b_)
            rows.append(cells)
        html(table_html(["Working condition", "Link with time off", "Link with new in job"], rows, numeric=(1, 2),
                        widths=["50%", "25%", "25%"]))
        if best:
            callout(f"The strongest pattern is between <b>{label(best[1]).lower()}</b> and "
                    f"<b>{label(best[2]).lower()}</b> ({best[0]:+.2f}".replace("-", "−") +
                    "). With only 8 industry groups this is a direction to explore, not a tested result: a link this "
                    "size can easily appear by chance with so few groups.", "What we can say")
        html("<p class='note'>Wholesale trade is counted with retail, because the Labour Force Survey reports them "
             "together. Industries are weighted by employment when regrouped.</p>")

    html("<hr class='rule'>")
    callout("<ol style='margin:.2rem 0 0;padding-left:1.2rem'>"
            "<li>This survey gives the first view of how private sector employees feel about their working conditions.</li>"
            "<li>It is one round, so it shows where conditions are weaker today, not whether they warn of what comes next.</li>"
            "<li>When Statistics Canada releases a second round, each industry group's change can be tested against "
            "later absence and job changes, the same way as page 1.</li></ol>", "Bottom line")


def page_needs():
    page_header("Question 4 of 4", "What would we need to predict?",
                "Prediction means using earlier signals to forecast later outcomes <b>for the same teams or "
                "organizations</b>. Public data is national and by industry, so these are the gaps to close.")

    section("What our findings say to collect", "Each finding points to a specific data need.")
    grid([
        card("Family days was the only promising lead",
             "Track family and caregiving leave by team, month by month, not just total sick days.",
             foot="From question 1", fixed=True),
        card("Combinations did not add warning",
             "Industry averages blur team differences. Test combinations again at team level before relying on them.",
             foot="From question 2", fixed=True),
        card("Intent to leave is what people say",
             "Link survey answers to actual departures, to learn whether saying it turns into leaving.",
             foot="From the employee survey", fixed=True),
        card("Worse conditions sit alongside more time off",
             "Ask about health, mistreatment and manager support in the pulse survey, and track them over time.",
             foot="From the working conditions survey", fixed=True),
    ], 4)

    section("Minimum data to start predicting",
            "With at least two to three years of history, earlier signals can be lined up with later outcomes.")
    html(table_html(["Data", "Level", "How often", "Why it matters"], [
        ["<b>Departures, with the reason</b><br><span class='note'>Quitting, retirement or internal move</span>",
         "Team", "Monthly", "The outcome to predict"],
        ["<b>Absence and family leave days</b>", "Team", "Monthly", "The strongest lead we found"],
        ["<b>Headcount, tenure and new hires</b>", "Team", "Monthly", "The base for every rate, and job churn"],
        ["<b>Open roles and time to fill</b>", "Team", "Monthly", "Shows outside pull and strain on those who stay"],
        ["<b>Short pulse survey</b><br><span class='note'>Intent to leave, workload, recognition, work life balance, manager support</span>",
         "Team", "Quarterly", "How people feel before they act"],
    ], widths=["38%", "12%", "14%", "36%"]))

    section("Where that data could come from")
    grid([
        card("From organizations", items=[
            "Who actually left, and why: retirement, promotion or quitting",
            "Absence and sick days by team, month by month",
            "The same teams tracked over time, so earlier signals can be lined up with later results",
            "Private partners named in the data room: Visier, Revelio Labs, Microsoft Viva, Workday Peakon"]),
        card("Public data to add next", items=[
            "<b>Canadian Survey on Working Conditions, next round:</b> the 2024 to 2025 round is loaded (page 5); a second round would let us test conditions as an early warning",
            "<b>Ontario WSIB claims:</b> lost time injuries by industry",
            "<b>Indeed Hiring Lab:</b> job postings, monthly",
            "<b>GSS Time Use:</b> time pressure and sleep",
            "<b>Federal departures by department:</b> to test whether intent to leave turns into leaving"]),
    ], 2)

    section("How an organization diagnostic could work", "A practical way to turn these signals into a client tool.")
    steps = [("Collect", "Monthly absence, exits and hiring by team, plus a short pulse on workload and trust."),
             ("Compare", "Each team against its own history and its industry, using the leading signals."),
             ("Flag", "Teams where a leading signal moves well past its own normal range. Add combinations only once "
                      "they prove useful at team level."),
             ("Ask", "Use the flags to decide where to investigate and which questions to ask.")]
    grid([card(h, t, num=i + 1) for i, (h, t) in enumerate(steps)], 4)

    section("Download the data", "Every row follows the data room's Common Data Schema: source, year, geography, "
            "industry, layer, construct, raw value and a standardized value (percentile among industries).")
    st.download_button("Download signals.csv", df.drop(columns=["year"]).to_csv(index=False), "signals.csv", "text/csv")


PAGES = {
    "Overview": page_start,
    "1. Leading signals": page_signals,
    "2. Signal combinations": page_combinations,
    "3. Confidence check": page_confidence,
    "4. Public sector": page_public,
    "5. Working conditions": page_conditions,
    "6. Path to prediction": page_needs,
}

with st.sidebar:
    html("<div class='brand'>Workplace Early<br>Warning Signals</div>"
         "<div class='brand-sub'>Intupact Group × Northeastern University</div>")
    st.write("")
    default = st.query_params.get("page", "Overview")
    choice = st.radio("Pages", list(PAGES), index=list(PAGES).index(default) if default in PAGES else 0,
                      label_visibility="collapsed")
    st.divider()
    html(f"<div class='side-meta'><b>Data</b><br>{df['source_id'].nunique()} public sources, "
         f"{df['year'].min()} to {df['year'].max()}<br>Statistics Canada"
         f"{'<br>Treasury Board of Canada' if (df['source_id'] == 'PSES').any() else ''}<br><br>"
         "<b>Team</b><br>Sanika<br>Nishtha<br>Jasfer</div>")

PAGES[choice]()
