# data/

Raw corpora are **not** committed to this repository. To reproduce, download
the CSDC-Rumor, CSDC-News, and CSDC-Legal datasets from THUNLP
(<https://covid19.thunlp.org/>) and place them under `raw/`:

```
data/
├── raw/
│   ├── CSDC-Rumor/
│   │   ├── fact.json
│   │   ├── rumor_weibo/
│   │   └── rumor_forward_comment/
│   ├── CSDC-News/
│   │   ├── news/          # per-day JSON files
│   │   └── comment/
│   └── CSDC-Legal/
├── processed/              # Parquet caches (built by scripts/01_preprocess.py)
└── external/               # stopwords + sentiment/emotion lexicons
                            # (downloaded by scripts/00_download_resources.py)
```

Once `raw/` is populated, run `python scripts/00_download_resources.py` then
`python scripts/01_preprocess.py` to build `external/` and `processed/`.
