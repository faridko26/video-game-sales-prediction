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
│   ├──             
│   ├──          
│   └──            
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


## Workflow

## Project Overview

This project investigates whether video game sales success can be predicted using historical game information and machine learning.

Using a dataset collected from VGChartz, we analyze relationships between game characteristics and reported sales performance. The project focuses on identifying patterns that may help distinguish commercially successful games from less successful releases.

Our approach includes data preprocessing, exploratory data analysis, feature engineering, machine learning, and model evaluation.

## Research Questions

1. Can video game characteristics predict commercial success?
2. Which features are most strongly associated with higher sales?
3. How accurately can machine learning models classify successful games?
4. Which classification algorithm performs best?
5. How does class imbalance affect prediction performance?

## Definition of Success

For this project, a successful video game is defined as a game with at least 1 million reported units sold.

- Successful (1): Sales >= 1 million units
- Unsuccessful (0): Sales < 1 million units

Games without reported sales are excluded from supervised model training because their actual success category is unknown.

This threshold provides a consistent classification target, although it does not account for development budgets or profitability.

## Project Workflow

### 1. Data Collection

   
## Team conventions

- Never overwrite `data/raw/`. Cleaning reads from `raw/` and writes to `processed/`.
- Code used by more than one notebook goes in `src/`.
- Log every cleaning decision in `docs/cleaning_log.md`.

## Data source

Sales data scraped from [VGChartz](https://www.vgchartz.com/) for educational use. VGChartz figures are estimates, not official sales numbers, and digital sales are largely missing.

## Reproducing the Analysis

The raw VGChartz dataset is already included in `data/raw/`. The scraper does not need to be rerun.

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
