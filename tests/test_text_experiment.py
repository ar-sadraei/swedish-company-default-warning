"""Text experiment helpers on made-up data."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import text_experiment as te  # noqa: E402


def test_clean_drops_digits_and_punctuation():
    assert te.clean("Bolaget (556000-0000) säljer CYKLAR, 2021!").split() == ["bolaget", "säljer", "cyklar"]


def test_out_of_fold_scores_do_not_memorise_the_row():
    rng = np.random.default_rng(5)
    n = 600
    words = [f"ord{i}" for i in range(300)]
    documents = [" ".join(rng.choice(words, 12)) for _ in range(n)]
    y = rng.integers(0, 2, n)  # labels unrelated to the words
    groups = np.arange(n)
    vec = te.TfidfVectorizer(min_df=2, ngram_range=(1, 1))
    matrix = vec.fit_transform(documents)
    inside = te.text_model().fit(matrix, y).decision_function(matrix)
    outside = te.out_of_fold_scores(matrix, y, groups)
    assert roc_auc_score(y, inside) > 0.8      # a model scoring its own rows memorises them
    assert roc_auc_score(y, outside) < 0.62    # out of fold it is close to chance
