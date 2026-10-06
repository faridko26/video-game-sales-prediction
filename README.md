# Predicting Video Game Sales Success

**COMP 641: Fundamentals of Data Science, CSUN, Fall 2026**

Federico Bailaque · Joseph Held · Farid Koushaneh · Moe Nasir

**Main question:** Can basic game data help predict whether a game becomes a hit?

## Project structure

```
├── data/
│   ├── raw/          # Scraped data, never edited by hand
│   └── processed/    # Final, model-ready data
├── notebooks/        # Numbered in the order they should be run
│   ├── 01_data_collection.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_evaluation.ipynb
├── src/              # Reusable code shared by notebooks           
│   ├── scrape_vgchartz.py  # VGChartz scraper
│   ├── clean.py            # Cleaning functions
│   ├── features.py         # Target label and features
│   └── model.py            # Train/test split and evaluation
├── reports/
│   ├── figures/      # Saved charts for slides and report
│   ├── proposal/     # Proposal slides
│   └── final/        # Final report and presentation
├── docs/
│   ├── data_dictionary.md  # What each cleaned column means
│   └── cleaning_log.md     # Every cleaning decision and why
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Workflow

1. **Collect:** 
2. **Clean:** 
3. **Explore:**
4. **Model:** 
5. **Evaluate:**

   
## Team conventions

- Never overwrite `data/raw/`. Cleaning reads from `raw/` and writes to `processed/`.
- Code used by more than one notebook goes in `src/`.
- Log every cleaning decision in `docs/cleaning_log.md`.

## Data source

Sales data scraped from [VGChartz](https://www.vgchartz.com/) for educational use. VGChartz figures are estimates, not official sales numbers, and digital sales are largely missing.
