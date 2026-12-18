"""Stage 3: does the management report text add anything to the figures?

The text is the narrative between the headings "Förvaltningsberättelse" and "Resultaträkning", read by
`src/text_extract.py` into `data/processed/text/` (run `ingest_reports.py --fetch-year YEAR --text`).

Plan, written and committed before any text result was looked at:

* Rows: the same rows as stage 1 that also have text. Everything is compared on exactly those rows.
  Text is a sample of the weekly files, so the figures-only model here is trained on fewer companies than
  in stage 1 and scores lower; only the paired comparison is meaningful.
* Train on reports filed in 2021, test on 2022 and on 2023. Nothing is tuned; every setting is fixed here.
* Three models: (1) figures only, the stage 1 LightGBM; (2) text only, TF-IDF of words and word pairs
  (lower case, no digits, words in at least 100 training texts, at most 20,000 terms, sublinear counts)
  with a logistic regression; (3) figures plus the text model's score as one extra feature, where the
  training rows get out-of-fold scores (5 folds, each company in one fold) so the score is not fitted on
  the row it describes.
* Vocabulary and idf weights come from the training year only.
* Main measure: paired ROC-AUC difference of (3) minus (1), with a 95% bootstrap interval, on 2022 and 2023.
* Also reported: text-only ROC-AUC, Brier skill, and the strongest words in each direction.
* Before running, I expect: text alone ranks clearly above chance (ROC-AUC 0.60 to 0.75) because it tells
  the business, which the figures do not; the gain over the figures is small, between 0 and 0.01;
  a gain above 0.02 would surprise me; and no measurable gain is a possible outcome that is reported as such.
* A language model reading the same text into fixed fields is a later step and needs a local model.
"""

from __future__ import annotations

import re
from datetime import date

import duckdb
import numpy as np
from lightgbm import LGBMClassifier  # noqa: F401  (settings come from train.boosted)
from scipy.special import logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import train as t

TEXT_GLOB = t.ROOT / "data" / "processed" / "text" / "*.parquet"
REPORT = t.ROOT / "reports" / "stage3_text.md"
TEST_YEARS = (2022, 2023)


def clean(text: str) -> str:
    """Lower case letters only: digits (including organisation numbers) and punctuation are dropped."""
    return re.sub(r"[^a-zåäöéü]+", " ", text.lower())


def vectoriser() -> TfidfVectorizer:
    return TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), min_df=100, max_features=20_000,
                           sublinear_tf=True, dtype=np.float32)


def text_model() -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=2000)


def out_of_fold_scores(matrix, y, groups, folds: int = 5) -> np.ndarray:
    """Log-odds from a text model that never saw the row it scores: each company sits in one fold."""
    scores = np.zeros(len(y))
    for train, test in StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=t.SEED).split(matrix, y, groups):
        scores[test] = text_model().fit(matrix[train], y[train]).decision_function(matrix[test])
    return scores


def load_text() -> dict[str, str]:
    """observation id -> management report text, for the report that observation is built from."""
    with duckdb.connect(str(t.WAREHOUSE), read_only=True) as db:
        rows = db.sql(f"""
            with text as (
                select orgnr, source_file, text,
                       cast(regexp_extract(filename, '(\\d{{4}})_[^/]*[.]parquet$', 1) as integer) as filing_year
                from read_parquet('{TEXT_GLOB}', filename = true) where text is not null
            )
            select f.observation_id, text.text
            from fct_observation as f
            inner join text using (orgnr, filing_year, source_file)
        """).fetchall()
    return dict(rows)


def main() -> None:
    x, y, years, groups = t.load()
    ids = np.char.add(np.char.add(groups.astype(str), "-"), years.astype(str))
    texts = load_text()
    has_text = np.array([i in texts for i in ids])
    x, y, years, groups, ids = x[has_text], y[has_text], years[has_text], groups[has_text], ids[has_text]
    documents = [texts[i] for i in ids]
    train = years == 2021
    if not train.any() or not any((years == year).any() for year in TEST_YEARS):
        raise SystemExit("needs text for reports filed in 2021 and at least one of 2022 and 2023")

    vec = vectoriser().fit([documents[i] for i in np.flatnonzero(train)])
    matrix = vec.transform(documents)
    oof = out_of_fold_scores(matrix[train], y[train], groups[train])
    text_final = text_model().fit(matrix[train], y[train])
    figure_cols = list(range(x.shape[1]))

    figures_only = t.boosted().fit(x[train], y[train])
    both = t.boosted().fit(np.column_stack([x[train], oof]), y[train])
    rate = y[train].mean()

    lines = [f"# Stage 3: does the management report text add anything? ({date.today()})", "",
             "Plan: see the top of `src/text_experiment.py` (written before any text result was seen).", "",
             f"Rows with text: {train.sum():,} filed in 2021 ({int(y[train].sum()):,} bankruptcies) for training; "
             "all models below see exactly the same rows.", "",
             "| Filing year | Companies | Bankruptcies | Figures only | Text only | Figures and text | "
             "Difference (figures and text minus figures only) |", "|---|---|---|---|---|---|---|"]
    for year in TEST_YEARS:
        mask = years == year
        if not mask.any():
            continue
        yt = y[mask]
        text_score = text_final.decision_function(matrix[mask])
        p_fig = figures_only.predict_proba(x[mask])[:, 1]
        p_both = both.predict_proba(np.column_stack([x[mask], text_score]))[:, 1]
        diff, (low, high) = t.auc_difference(yt, p_both, p_fig)
        f_low, f_high = t.auc_interval(yt, p_fig)
        lines.append(f"| {year} | {mask.sum():,} | {int(yt.sum()):,} | {roc_auc_score(yt, p_fig):.3f} "
                     f"({f_low:.3f} to {f_high:.3f}) | {roc_auc_score(yt, text_score):.3f} | "
                     f"{roc_auc_score(yt, p_both):.3f} | {diff:+.3f} ({low:+.3f} to {high:+.3f}) |")
        skill = lambda p: 1 - brier_score_loss(yt, p) / brier_score_loss(yt, np.full(len(yt), rate))  # noqa: E731
        lines.append(f"| {year}, Brier skill against the 2021 rate | | | {skill(p_fig):.3f} | | {skill(p_both):.3f} | |")

    terms = np.array(vec.get_feature_names_out())
    order = np.argsort(text_final.coef_[0])
    lines += ["", "## Words and word pairs with the strongest weights (text-only model)", "",
              "Higher risk: " + ", ".join(terms[order[::-1][:20]]), "",
              "Lower risk: " + ", ".join(terms[order[:20]]), ""]
    REPORT.write_text("\n".join(lines) + "\n")
    print(REPORT.read_text())

    import track
    track.log_run("3 text experiment", {"vocabulary": len(terms), "train_rows": int(train.sum()), "ngrams": "1-2",
                                          "min_df": 100}, {}, [REPORT], tags={"stage": "3"})


if __name__ == "__main__":
    main()
