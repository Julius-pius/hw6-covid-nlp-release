"""End-to-end pipeline for HW6.

Run on the GPU box after dependencies are installed and data is placed under
C:/HW6/data/raw/ (or the equivalent path on Linux).

Steps can be skipped individually with --skip-STEP flags. Each step is just a
subprocess call to a numbered script in scripts/, so partial runs are easy.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("resources", ["scripts/00_download_resources.py"]),
    ("preprocess", ["scripts/01_preprocess.py"]),
    ("eda", ["scripts/02_eda.py"]),
    ("rumor_baselines", ["scripts/03_rumor_baselines.py"]),
    ("rumor_textcnn", ["scripts/04_rumor_textcnn.py"]),
    # Default: two base models (bert-base-chinese + chinese-roberta-wwm-ext)
    ("rumor_bert", ["scripts/05_rumor_bert.py"]),
    # Large RoBERTa as a separate step so its ~3x heavier run can be skipped
    # independently and its results land in rumor_bert_large.json.
    ("rumor_bert_large", [
        "scripts/05_rumor_bert.py",
        "--config", "configs/rumor_bert_large.yaml",
        "--models", "hfl/chinese-roberta-wwm-ext-large",
        "--binary-batch-size", "16",
        "--output-suffix", "large",
    ]),
    ("propagation", ["scripts/06_propagation.py"]),
    ("sentiment_lexicon", ["scripts/07_sentiment_lexicon.py"]),
    ("sentiment_bert", ["scripts/08_sentiment_bert.py"]),
    ("topic_model", ["scripts/09_topic_model.py"]),
    ("legal_ie", ["scripts/10_legal_ie.py"]),
    ("cross_analysis", ["scripts/11_cross_analysis.py"]),
    # Extensions (A, B, C)
    ("comment_sentiment", ["scripts/12_comment_sentiment.py"]),
    ("reading_comprehension", ["scripts/13_reading_comprehension.py"]),
    ("entity_linking", ["scripts/14_entity_linking.py"]),
]


def main():
    ap = argparse.ArgumentParser()
    for name, _ in STEPS:
        ap.add_argument(f"--skip-{name}", action="store_true")
    ap.add_argument("--only", nargs="+", default=None,
                    help="run only these step names")
    args = ap.parse_args()

    for name, argv in STEPS:
        if args.only and name not in args.only:
            continue
        if getattr(args, f"skip_{name}", False):
            print(f"[skip] {name}")
            continue
        script = argv[0]
        extra = argv[1:]
        cmd = [sys.executable, str(ROOT / script), *extra]
        print(f"\n=== {name}: {' '.join(cmd)} ===")
        r = subprocess.run(cmd, cwd=str(ROOT))
        if r.returncode != 0:
            print(f"[error] step '{name}' failed with code {r.returncode}")
            sys.exit(r.returncode)
    print("\nall done.")


if __name__ == "__main__":
    main()
