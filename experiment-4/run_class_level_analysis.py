"""Class-level analysis - WHY do the models fail differently? Per-class
performance and error analysis.

Owner: Pranali

Explains WHY logistic regression, kNN and the MLP fail differently. Each model
is trained on the clean 50k training split with hyperparameters frozen from
validation tuning (seed 0), then evaluated on the official test set in three
conditions: clean, Gaussian noise sigma = 0.3, and a missing 10x10 region
(test images only; same generators as the noise and missing-regions experiments).

Downloads Fashion-MNIST into ./data/fashion_mnist, then writes into ./results:
  validation_tuning.csv
  per_class_recall.csv        recall per class x model x condition
  top_confusions.csv          most frequent (true -> predicted) errors
  model_disagreements.csv     how often one model is right and another wrong
  confusion_<condition>.png   row-normalised confusion matrices
  per_class_recall.png        recall per class on the clean test set
  errors_<model>.png          misclassified clean test images
  logreg_templates.png        logistic regression weights per class
  settings.json

Usage: python run_class_level_analysis.py [--quick]
"""
import argparse
import gzip
import json
import platform
import time
import urllib.request
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid, NearestNeighbors
from sklearn.neural_network import MLPClassifier

# Tiny training subsets make the MLP clip batch_size to the sample size; harmless.
warnings.filterwarnings("ignore", message="Got `batch_size` less than 1")


# ---------------------------------------------------------------------------
# Settings shared with every experiment (identical in each script so all
# experiments use the same split, models and tuning budget)
# ---------------------------------------------------------------------------
SEED = 0                          # train/validation split seed (same as kNN ablation)
SEEDS = [0, 1, 2]                 # repeats for stochastic procedures
N_CLASSES = 10
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
BASELINES = ["majority", "nearest_centroid"]
MODELS = ["logreg", "knn", "mlp"]
LABELS = {"majority": "Majority", "nearest_centroid": "Nearest centroid",
          "logreg": "Logistic regression", "knn": "kNN", "mlp": "MLP"}

# Comparable tuning budget: 6 configurations per model, chosen on validation
# accuracy only. The kNN grid is the kNN ablation's grid, so k = 3 is selected.
TUNING_GRIDS = {
    "logreg": [{"C": c} for c in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]],
    "knn": [{"n_neighbors": k} for k in [1, 3, 5, 7, 9, 15]],
    "mlp": [{"hidden_layer_sizes": h, "alpha": a}
            for h in [(256,), (256, 128), (512, 256)] for a in [1e-4, 1e-3]],
}

BASE_URL = ("https://raw.githubusercontent.com/zalandoresearch/"
            "fashion-mnist/master/data/fashion/")
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data" / "fashion_mnist"
RESULTS_DIR = SCRIPT_DIR / "results"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]


# ---------------------------------------------------------------------------
# Data: download, load, scale, split
# ---------------------------------------------------------------------------
def download_dataset():
    """Download the four official Fashion-MNIST data files if not present."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        destination = DATA_DIR / filename
        if destination.exists():
            continue
        print(f"Downloading {filename}...")
        request = urllib.request.Request(
            BASE_URL + filename, headers={"User-Agent": "Fashion-MNIST course project"})
        with urllib.request.urlopen(request, timeout=120) as response:
            destination.write_bytes(response.read())


def load_dataset():
    """Read Fashion-MNIST IDX files from this script's local data directory."""
    download_dataset()

    def read(filename, offset, count, shape):
        with gzip.open(DATA_DIR / filename, "rb") as stream:
            data = np.frombuffer(stream.read(), dtype=np.uint8, offset=offset)
        if data.size != count * int(np.prod(shape)):
            raise ValueError(f"Unexpected data size in {filename}")
        return data.reshape((count,) + shape)

    x_train = read(FILES[0], 16, 60000, (28, 28))
    y_train = read(FILES[1], 8, 60000, ())
    x_test = read(FILES[2], 16, 10000, (28, 28))
    y_test = read(FILES[3], 8, 10000, ())
    return x_train, y_train, x_test, y_test


def flatten_scale(images):
    """Flatten 28x28 images and scale pixel intensities into [0, 1]."""
    return images.reshape(len(images), 784).astype(np.float32) / 255.0


def prepare_data(quick=False):
    """Stratified 50k train / 10k validation split of the official training
    data (seed 0, identical to the kNN ablation). The official 10k test set
    is only used for final evaluation.
    """
    x_all_img, y_all, x_test_img, y_test = load_dataset()
    x_all, x_test = flatten_scale(x_all_img), flatten_scale(x_test_img)
    x_train, x_val, y_train, y_val = train_test_split(
        x_all, y_all, test_size=10000, stratify=y_all, random_state=SEED)
    d = dict(x_train=x_train, y_train=y_train.astype(np.int64),
             x_val=x_val, y_val=y_val.astype(np.int64),
             x_test=x_test, y_test=y_test.astype(np.int64))
    if quick:   # tiny subset for a smoke test - never report these numbers
        rng = np.random.default_rng(0)
        for split, n in [("train", 3000), ("val", 1000), ("test", 1000)]:
            idx = rng.choice(len(d[f"y_{split}"]), size=n, replace=False)
            d[f"x_{split}"], d[f"y_{split}"] = d[f"x_{split}"][idx], d[f"y_{split}"][idx]
    print(f"Train={len(d['y_train'])}, validation={len(d['y_val'])}, test={len(d['y_test'])}")
    return d


def add_test_noise(images, sigma, seed):
    """Gaussian noise on test inputs only, clipped to [0, 1].
    Same generator as the kNN ablation, so noisy test images are identical."""
    if sigma == 0:
        return images.copy()
    rng = np.random.default_rng([seed, int(round(sigma * 1000)), 1])
    noisy = images + rng.normal(0.0, sigma, images.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def add_test_occlusion(images, size, seed):
    """Zero out one random size x size square per test image (missing region)."""
    if size == 0:
        return images.copy()
    rng = np.random.default_rng([seed, size, 2])
    imgs = images.reshape(-1, 28, 28).copy()
    rows = rng.integers(0, 28 - size + 1, len(imgs))
    cols = rng.integers(0, 28 - size + 1, len(imgs))
    for i, (r, c) in enumerate(zip(rows, cols)):
        imgs[i, r:r + size, c:c + size] = 0.0
    return imgs.reshape(len(imgs), 784)


# ---------------------------------------------------------------------------
# Models, scoring and validation tuning
# ---------------------------------------------------------------------------
def build_model(name, params=None, seed=0):
    params = dict(params or {})
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "nearest_centroid":
        return NearestCentroid()
    if name == "logreg":        # lbfgs: deterministic for fixed data
        return LogisticRegression(max_iter=300, tol=1e-3, **params)
    if name == "knn":           # exact Euclidean, uniform votes (as in kNN ablation)
        return KNeighborsClassifier(algorithm="brute", weights="uniform", n_jobs=-1, **params)
    if name == "mlp":
        return MLPClassifier(solver="adam", learning_rate_init=1e-3, batch_size=256,
                             max_iter=60, early_stopping=True, validation_fraction=0.1,
                             n_iter_no_change=5, random_state=seed, **params)
    raise ValueError(name)


def scores(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro")}


def tune_models(d):
    """Pick each model's configuration by validation accuracy (6 configs each).
    Ties keep the first (simplest) configuration."""
    rows, best = [], {}
    for name in BASELINES:
        m = build_model(name).fit(d["x_train"], d["y_train"])
        rows.append({"model": name, "params": "{}", **scores(d["y_val"], m.predict(d["x_val"]))})

    # kNN: neighbours computed once, every k scored from the same list
    ks = [p["n_neighbors"] for p in TUNING_GRIDS["knn"]]
    nn = NearestNeighbors(n_neighbors=max(ks), algorithm="brute", n_jobs=-1).fit(d["x_train"])
    neigh = d["y_train"][nn.kneighbors(d["x_val"], return_distance=False)]
    votes = np.cumsum(np.eye(N_CLASSES, dtype=np.int16)[neigh], axis=1)
    for k in ks:
        rows.append({"model": "knn", "params": json.dumps({"n_neighbors": k}),
                     **scores(d["y_val"], votes[:, k - 1, :].argmax(axis=1))})

    for name in ["logreg", "mlp"]:
        for params in TUNING_GRIDS[name]:
            t = time.time()
            m = build_model(name, params, seed=0).fit(d["x_train"], d["y_train"])
            rows.append({"model": name, "params": json.dumps(params),
                         **scores(d["y_val"], m.predict(d["x_val"]))})
            print(f"  tuned {name} {params}: val acc {rows[-1]['accuracy']:.4f} ({time.time() - t:.0f}s)")

    table = pd.DataFrame(rows)
    for name in MODELS:
        sub = table[table.model == name]
        chosen = json.loads(sub.loc[sub.accuracy.idxmax(), "params"])
        if "hidden_layer_sizes" in chosen:
            chosen["hidden_layer_sizes"] = tuple(chosen["hidden_layer_sizes"])
        best[name] = chosen
        print(f"Validation-selected {name}: {chosen} (val acc {sub.accuracy.max():.4f})")
    table.to_csv(RESULTS_DIR / "validation_tuning.csv", index=False)
    return best


def summarise(raw, keys):
    return (raw.groupby(keys, as_index=False)
            .agg(accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                 macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                 runs=("accuracy", "size"))
            .fillna(0.0))


STYLE = {"majority": dict(color="#9e9e9e", ls=":"),
         "nearest_centroid": dict(color="#9e9e9e", ls="--"),
         "logreg": dict(color="#1f77b4", marker="o"),
         "knn": dict(color="#ff7f0e", marker="s"),
         "mlp": dict(color="#2ca02c", marker="^")}


def plot_curve(summary, x_col, xlabel, title, filename, logx=False):
    """One line per model: test accuracy mean +/- sd against severity."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name in BASELINES + MODELS:
        s = summary[summary.model == name].sort_values(x_col)
        ax.errorbar(s[x_col], s["accuracy_mean"], yerr=s["accuracy_std"],
                    capsize=3, label=LABELS[name], **STYLE[name])
    if logx:
        ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel="Test accuracy (mean ± sd)", title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=160)
    plt.close(fig)


def save_settings(extra):
    settings = {
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "split_seed": SEED, "seeds": SEEDS, "primary_metric": "test accuracy",
        "training_size": 50000, "validation_size": 10000, "test_size": 10000,
        "tuning_grids": {k: [{p: (list(v) if isinstance(v, tuple) else v) for p, v in c.items()}
                             for c in g] for k, g in TUNING_GRIDS.items()},
        **extra,
    }
    with open(RESULTS_DIR / "settings.json", "w") as stream:
        json.dump(settings, stream, indent=2, default=lambda o: list(o) if isinstance(o, tuple) else str(o))


# ---------------------------------------------------------------------------
# Experiment 4
# ---------------------------------------------------------------------------
CONDITIONS = {
    "clean": lambda x: x,
    "noise_0.3": lambda x: add_test_noise(x, 0.3, 0),
    "missing_region_10": lambda x: add_test_occlusion(x, 10, 0),
}


def plot_confusions(y, preds, condition):
    fig, axes = plt.subplots(1, len(MODELS), figsize=(18, 5.5))
    for ax, name in zip(axes, MODELS):
        cm = confusion_matrix(y, preds[(name, condition)], labels=range(N_CLASSES),
                              normalize="true")
        image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                if cm[i, j] >= 0.05:
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(N_CLASSES), CLASS_NAMES, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(N_CLASSES), CLASS_NAMES, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_title(f"{LABELS[name]} ({condition})")
    axes[0].set_ylabel("True")
    fig.colorbar(image, ax=axes, shrink=0.8, label="Row-normalised rate")
    fig.savefig(RESULTS_DIR / f"confusion_{condition}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_errors(x, y, pred, name, n=24):
    wrong = np.flatnonzero(pred != y)
    if len(wrong) == 0:
        return
    pick = np.random.default_rng(0).choice(wrong, size=min(n, len(wrong)), replace=False)
    rows = int(np.ceil(len(pick) / 8))
    fig, axes = plt.subplots(rows, 8, figsize=(12.8, rows * 1.9), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), pick):
        ax.imshow(x[i].reshape(28, 28), cmap="gray_r")
        ax.set_title(f"T: {CLASS_NAMES[y[i]]}\nP: {CLASS_NAMES[pred[i]]}", fontsize=7)
    fig.suptitle(f"{LABELS[name]}: misclassified clean test images (T = true, P = predicted)")
    fig.savefig(RESULTS_DIR / f"errors_{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_logreg_templates(logreg):
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.8))
    for c, ax in enumerate(axes.ravel()):
        w = logreg.coef_[c].reshape(28, 28)
        ax.imshow(w, cmap="RdBu_r", vmin=-np.abs(w).max(), vmax=np.abs(w).max())
        ax.set_title(CLASS_NAMES[c], fontsize=9)
        ax.axis("off")
    fig.suptitle("Logistic regression weights per class (red = evidence for, blue = against)")
    fig.savefig(RESULTS_DIR / "logreg_templates.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(quick=False):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Fashion-MNIST from the experiment data folder...")
    d = prepare_data(quick)
    y = d["y_test"]

    print("Selecting hyperparameters on clean validation data...")
    best = tune_models(d)

    print("Training models on clean training images (seed 0)...")
    fitted = {name: build_model(name, best[name], seed=0).fit(d["x_train"], d["y_train"])
              for name in MODELS}
    preds = {}
    for condition, transform in CONDITIONS.items():
        x_eval = transform(d["x_test"])
        for name, model in fitted.items():
            preds[(name, condition)] = model.predict(x_eval)
        print(f"Evaluated condition: {condition}")

    # 1. recall per class
    rows = []
    for (name, condition), p in preds.items():
        rec = recall_score(y, p, labels=range(N_CLASSES), average=None, zero_division=0)
        rows += [{"model": name, "condition": condition, "class": CLASS_NAMES[c],
                  "recall": rec[c], "accuracy_overall": accuracy_score(y, p)}
                 for c in range(N_CLASSES)]
    per_class = pd.DataFrame(rows)
    per_class.to_csv(RESULTS_DIR / "per_class_recall.csv", index=False)
    print(per_class.pivot_table(index="class", columns=["condition", "model"], values="recall")
          .reindex(CLASS_NAMES).round(3).to_string())

    # 2. most frequent confusions (true -> predicted)
    rows = []
    for (name, condition), p in preds.items():
        cm = confusion_matrix(y, p, labels=range(N_CLASSES))
        np.fill_diagonal(cm, 0)
        for t, q in zip(*np.unravel_index(np.argsort(cm, axis=None)[::-1][:5], cm.shape)):
            rows.append({"model": name, "condition": condition, "true": CLASS_NAMES[t],
                         "predicted": CLASS_NAMES[q], "count": int(cm[t, q]),
                         "share_of_all_errors": cm[t, q] / max(cm.sum(), 1)})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "top_confusions.csv", index=False)

    # 3. where models disagree: A right and B wrong
    rows = [{"condition": c, "A": a, "B": b,
             "A_right_B_wrong": int(((preds[(a, c)] == y) & (preds[(b, c)] != y)).sum())}
            for c in CONDITIONS for a in MODELS for b in MODELS if a != b]
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "model_disagreements.csv", index=False)

    # 4. figures
    for condition in CONDITIONS:
        plot_confusions(y, preds, condition)
    clean = per_class[per_class.condition == "clean"].pivot(
        index="class", columns="model", values="recall").reindex(CLASS_NAMES)[MODELS]
    ax = clean.rename(columns=LABELS).plot.bar(figsize=(10, 4), width=0.8)
    ax.set(ylabel="Recall (clean test set)", xlabel="", ylim=(0, 1))
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "per_class_recall.png", dpi=160)
    plt.close()
    for name in MODELS:
        plot_errors(d["x_test"], y, preds[(name, "clean")], name)
    plot_logreg_templates(fitted["logreg"])

    save_settings({
        "research_question_part": "why the models fail differently (class level)",
        "setting": "models trained on clean data; clean, noisy and occluded test images",
        "conditions": {"clean": "no change", "noise_0.3": "Gaussian sigma 0.3, seed 0",
                       "missing_region_10": "one random 10x10 square set to 0, seed 0"},
        "model_seed": 0,
        "validation_selected_hyperparameters": best,
        "quick_mode": quick,
    })
    print(f"\nFinished. Results saved in {RESULTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="tiny subset smoke test (do not report)")
    main(parser.parse_args().quick)
