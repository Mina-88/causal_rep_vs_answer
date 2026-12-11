
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

from config import PERMUTATIONS, SEED
from core import linear_classifier


def _null_score(x_train, shuffled, x_test, y_test, random_state):
    clf = linear_classifier(random_state)
    clf.fit(x_train, shuffled)
    return balanced_accuracy_score(y_test, clf.predict(x_test))


def permutation_probe_test(train_features, train_labels, test_features, test_labels, observed_score, *,
                           repetitions=PERMUTATIONS, seed=SEED, n_jobs=1) -> dict:
    """Refit the same probe with shuffled training labels and score on real test labels."""
    x_train = np.asarray(train_features, dtype=np.float32)
    x_test = np.asarray(test_features, dtype=np.float32)
    y_train = np.asarray(train_labels, dtype=int)
    y_test = np.asarray(test_labels, dtype=int)
    rng = np.random.default_rng(seed)
    tasks = []
    for repetition in range(repetitions):
        shuffled = rng.permutation(y_train)
        random_state = (seed + repetition) % (2**32)
        tasks.append(delayed(_null_score)(x_train, shuffled, x_test, y_test, random_state))
    scores = Parallel(n_jobs=n_jobs, prefer="threads")(tasks)
    null = np.array(scores, dtype=float)
    exceedances = int((null >= observed_score).sum())
    return {"repetitions": repetitions, "observed": float(observed_score), "exceedances": exceedances,
            "p_value": float((1 + exceedances) / (repetitions + 1)), "null_mean": float(null.mean()),
            "null_q95": float(np.quantile(null, 0.95)), "null_scores": null}
