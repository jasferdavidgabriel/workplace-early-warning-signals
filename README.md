# Workplace Early Warning Signals

**Intupact Group × Northeastern University** · MPS Analytics Capstone
Team: Sanika, Nishtha, Jasfer

An interactive dashboard and a reproducible data pipeline that test what Canadian public data can
tell a business owner about workplace problems (turnover, absence, people planning to leave)
**before** they happen, and what data it would take to actually predict them.

<<<<<<< HEAD
**Live dashboard:** https://workplace-early-warning-signals-snj.streamlit.app/
=======
**Live dashboard:** [workplace-early-warning-signals-snj.streamlit.app](https://workplace-early-warning-signals-snj.streamlit.app)
>>>>>>> ce9d33f (Add Canadian Survey on Working Conditions: new page 5, report and README updates)

---

## Four questions

| # | Question | Dashboard page |
|---|----------|----------------|
| 1 | Which signals are the strongest early warnings? | 1. Leading signals |
| 2 | Are combinations of signals more meaningful than single signals? | 2. Signal combinations |
| 3 | What can we confidently say, and what is only an interesting observation? | 3. Confidence check |
| 4 | What data would we need to actually predict? | 6. Path to prediction |
|   | Applying the diagnostic to one real sector | 4. Public sector |
|   | Comparing working conditions across all industries | 5. Working conditions |

## Headline findings

- **One promising lead.** Industries with more family days saw a bigger rise in staff new in their
  job the next year (+0.16, same direction in 6 of 8 years, 8.1% chance of a fluke). No signal is
  strong enough to rely on alone.
- **Combinations did not help.** 0 of 17 pair tests passed; 14 of 17 did worse than the best
  single signal.
- **Public sector.** Public administration has the highest absence of any industry every year.
  Across about 70 federal departments, lower work life balance goes with higher intent to leave
  (−0.36), and all four workplace ratings moved in the expected direction from 2022 to 2024.
- **Working conditions.** In the national Canadian Survey on Working Conditions (2024 to 2025),
  public sector employees report more mistreatment (49% vs 28%), more unpaid work (25% vs 11%) and
  less time to do the job (70% vs 81%) than private employees. Health care is the weakest of 8
  industry groups on 5 of 6 key measures, and groups with worse conditions have more time off.
- **Bottom line.** Public, industry level data can describe workplace problems but cannot yet
  predict them. Prediction needs monthly team level data with two to three years of history.

Every number on the dashboard is calculated live from `data/signals.csv`, so it updates itself
when the data is refreshed.

---

## Tech stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.10+ |
| Dashboard | [Streamlit](https://streamlit.io) (multi page app with custom CSS) |
| Charts | [Plotly](https://plotly.com/python/) |
| Data processing | [pandas](https://pandas.pydata.org), [NumPy](https://numpy.org) |
| Statistics | Spearman rank correlation, within year comparison, permutation tests (2,000 shuffles), year by year consistency checks |
| Data format | The client's Common Data Schema (one tidy CSV) |
| Hosting | Streamlit Community Cloud, deployed from this GitHub repository |
| Version control | Git and GitHub |

## Data sources (public, 2017 to 2025)

| Source | Table | What it measures |
|--------|-------|------------------|
| Statistics Canada, Labour Force Survey | 14-10-0191 | Time off, sick days, family days by industry and government level |
| Statistics Canada, Labour Force Survey | 14-10-0054 | Job tenure and share of staff new in their job, by industry |
| Statistics Canada, Labour Force Survey | 14-10-0196 | Absence, government vs private, by gender |
| Statistics Canada, Labour Force Survey | 14-10-0027 | Employment, government vs private |
| Statistics Canada, Labour Force Survey | 14-10-0125 | People who left a job because they were dissatisfied, by age |
| Statistics Canada, Job Vacancy and Wage Survey | 14-10-0400 | Job vacancies by industry |
| Treasury Board of Canada, Public Service Employee Survey | Open data | Intent to leave and workplace ratings by federal department (2019, 2020, 2022, 2024) |
| Statistics Canada, Canadian Survey on Working Conditions | PUMF, [10.25318/142500012026001-eng](https://doi.org/10.25318/142500012026001-eng) | Working conditions for about 23,000 workers, public vs private and 8 industry groups (2024 to 2025) |

All sources are harmonized to 16 industries. The working conditions survey only reports 8 broad groups, so the dashboard regroups the 16 industries into those 8 when comparing the two.

---

## Repository structure

```
capstone-dashboard/
├── app.py                     # The Streamlit dashboard (all pages)
├── pipeline/
│   ├── build_signals.py       # Turns raw StatCan and PSES files into data/signals.csv
│   └── inspect_files.py       # Helper: prints columns and sample rows of raw files
├── data/
│   └── signals.csv            # Clean dataset in the Common Data Schema (committed)
├── .streamlit/config.toml     # Theme and server settings
├── requirements.txt
└── README.md
```

Raw downloads go in `raw/` (and `raw/new_downloads/` for the employee survey). They are large, so
`raw/` is listed in `.gitignore` and is never pushed to GitHub.

## Run it locally

```bash
git clone https://github.com/<your-account>/<this-repo>.git
cd <this-repo>
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at http://localhost:8501. The repository already includes a built
`data/signals.csv`, so no raw files are needed to view the dashboard.

## Rebuild the data (only when raw data changes)

1. Download the tables above from Statistics Canada (CSV, full table) and the PSES files from
   open.canada.ca (`subset-4-sous-ensemble-4_hist.csv` and `main-principal.csv`).
2. Put the StatCan files in `raw/` and the PSES files in `raw/new_downloads/`.
   Unzip the Canadian Survey on Working Conditions PUMF into `raw/new_downloads/cswc/` (on a Mac use
   `ditto -x -k file.zip raw/new_downloads/cswc`, then rename the data folder to `Data`).
3. Run:

```bash
python3 pipeline/build_signals.py
```

This writes `data/signals.csv`. Commit and push it, and the hosted dashboard updates.

## Data schema

Every row of `data/signals.csv` follows the client's Common Data Schema:

`source_id, observation_date, country, province_state, industry_naics, industry_code,
architecture_layer, construct, subgroup, raw_variable, raw_value, standardized_value, unit, notes`

`standardized_value` is the percentile rank among industries for that year.

## Method in brief

For each signal we ask: did industries that scored worse this year see a bigger rise in a problem
the next year? Three checks decide the verdict.

1. **Strength:** Spearman rank correlation (−1 to +1), comparing industries within the same year
   so nationwide swings such as COVID do not create fake links.
2. **Consistency:** how many years the link pointed the same way.
3. **Chance of a fluke:** industries shuffled at random 2,000 times within each year.

| Verdict | Strength | Consistency | Chance of a fluke |
|---------|----------|-------------|-------------------|
| Usable lead | 0.3 or more | at least 70% of years | under 5% |
| Promising | 0.1 to 0.3 | at least 70% of years | under 10% |

The scorecard ranks each industry against the other 15 on Absence, Job churn and Outside pull,
averages related measures, and splits industries into thirds. "High" means the most concerning
third: where to start asking questions, not a prediction.

## Limitations

- Public data is national and by industry, not by team, so it cannot predict for a single
  organization.
- Intent to leave is what people say, not who actually left, and includes moves within government.
- Findings show signals moving together, not cause.

---

_Built for Intupact Group as part of the Northeastern University MPS Analytics capstone._
