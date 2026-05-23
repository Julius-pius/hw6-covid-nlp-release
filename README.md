# HW6 — COVID-19 Social Data Analysis

Multi-source NLP analysis of the COVID-19 information ecosystem on Chinese social
media, using the THUNLP CSDC datasets (Rumor, News, Legal).

## Project layout

```
HW6/
├── configs/               # YAML configs for each trainable model
├── data/
│   ├── raw/               # Original downloads (not in git)
│   ├── processed/         # Cleaned parquet caches
│   └── external/          # Sentiment lexicons, stopwords, etc.
├── src/
│   ├── paths.py           # Path constants
│   ├── utils.py           # Logging & IO helpers
│   ├── preprocess/        # Data loaders + text cleaning
│   ├── rumor/             # Module 1: rumor detection
│   ├── sentiment/         # Module 2: news sentiment + topics
│   ├── legal/             # Module 3: legal doc IE
│   └── cross/             # Module 4: cross-dataset analysis
├── scripts/               # Thin CLI entrypoints (one per step)
├── notebooks/             # EDA notebook
├── outputs/               # Models, figures, tables, logs
└── report/                # Final report (markdown + PDF)
```

## Setup

```bash
python -m venv venv
source venv/bin/activate          # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Data

Download from `https://data.thunlp.org/covid19/`:

- `rumor.zip`       → unzip to `data/raw/rumor/`
- `news.zip`        → unzip to `data/raw/news/`
- `legal_doc.json`  → place in `data/raw/`

## Running the pipeline

```bash
# Full end-to-end
python run_all.py

# Or step by step
python scripts/01_preprocess.py         # build parquet caches
python scripts/02_eda.py                # EDA figures
python scripts/03_rumor_baselines.py    # TF-IDF + LR/SVM
python scripts/04_rumor_textcnn.py      # TextCNN
python scripts/05_rumor_bert.py         # BERT / RoBERTa
python scripts/06_propagation.py        # rumor propagation features
python scripts/07_sentiment_lexicon.py  # lexicon scoring
python scripts/08_sentiment_bert.py     # BERT sentiment (weak-supervised)
python scripts/09_topic_model.py        # BERTopic
python scripts/10_legal_ie.py           # legal info extraction
python scripts/11_cross_analysis.py     # cross-dataset correlation
```

Outputs land in `outputs/` and are referenced by the final report in `report/`.
