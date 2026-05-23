from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"

RUMOR_RAW = RAW / "rumor" / "rumor"
RUMOR_WEIBO = RUMOR_RAW / "rumor_weibo"
RUMOR_FWD = RUMOR_RAW / "rumor_forward_comment"
RUMOR_FACT = RUMOR_RAW / "fact.json"

NEWS_RAW = RAW / "news" / "news"
NEWS_DATA = NEWS_RAW / "data"
NEWS_COMMENT = NEWS_RAW / "comment"

LEGAL_RAW = RAW / "legal_doc.json"

OUTPUTS = ROOT / "outputs"
MODELS = OUTPUTS / "models"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
LOGS = OUTPUTS / "logs"

REPORT = ROOT / "report"
CONFIGS = ROOT / "configs"

for p in [PROCESSED, EXTERNAL, MODELS, FIGURES, TABLES, LOGS]:
    p.mkdir(parents=True, exist_ok=True)
