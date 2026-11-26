from skdim.id import TwoNN
import numpy as np
from matplotlib import pyplot as plt
import os
from datetime import datetime   

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)




def intrinsic_dim_twonn(df):
    """Estimate global intrinsic dimension using scikit-dimension's TwoNN."""
    X = df.values.astype(float)
    estimator = TwoNN()
    return estimator.fit_transform(X)


def intrinsic_dim_twonn_shuffled(df, n_shuffles=3, seed=0):
    """TwoNN ID after permuting each column independently.
    Keeps each feature's marginal distribution, destroys dependence
    between features (null baseline). Returns mean and std."""
    X = df.values.astype(float)
    rng = np.random.default_rng(seed)
    ids = [TwoNN().fit_transform(rng.permuted(X, axis=0))
           for _ in range(n_shuffles)]
    return np.mean(ids), np.std(ids)



def plot_id_summary(results, metrics, metric="f1_macro", output_dir=None,
                    prefix="royer", figsize=(8, 4.5), label_fontsize=7,
                    marker="_", color="black", markersize=12):
    """Left: ID vs shuffled ID. Right: MLP metric vs shuffled ID
    (mean, min-max over splits). Both panels share the shuffled-ID x-axis.
    marker / color / markersize: any matplotlib marker and colour
    (default: black horizontal line)."""
    if metric not in metrics:
        raise ValueError(f"metric must be one of {list(metrics)}")
    mean_key, scores_key, ylabel = metrics[metric]

    ids = np.asarray([r["intrinsic_dim"] for r in results], dtype=float).ravel()
    ids_shuf = np.asarray([r["intrinsic_dim_shuffled"] for r in results], dtype=float)
    ids_shuf_std = np.asarray([r["intrinsic_dim_shuffled_std"] for r in results], dtype=float)
    labels = [r["group"] for r in results]
    means = np.array([r[mean_key] for r in results])
    mins = np.array([np.min(r[scores_key]) for r in results])
    maxs = np.array([np.max(r[scores_key]) for r in results])

    style = dict(fmt=marker, color=color, ecolor=color,
                 markersize=markersize, capsize=0, linestyle="none")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Shared x-limits (shuffled ID, including its SD) for both panels
    lo = ids_shuf - ids_shuf_std
    hi = ids_shuf + ids_shuf_std
    x_pad = 0.05 * max(hi.max() - lo.min(), 1.0)
    xlim = (max(0.0, lo.min() - x_pad), hi.max() + x_pad)
    xlabel = "ID (TwoNN), features shuffled"

    # --- Left: ID vs shuffled ID ---
    y_pad1 = 0.05 * max(np.ptp(ids), 1.0)
    ylim1 = (max(0.0, ids.min() - y_pad1), ids.max() + y_pad1)
    d = [min(xlim[0], ylim1[0]), max(xlim[1], ylim1[1])]
    ax1.plot(d, d, "--", c="grey", lw=1, label="y = x")
    ax1.errorbar(ids_shuf, ids, xerr=ids_shuf_std, **style)
    for x, y, lab in zip(ids_shuf, ids, labels):
        ax1.annotate(lab, (x, y), fontsize=label_fontsize,
                     xytext=(4, 4), textcoords="offset points")
    ax1.set(xlim=xlim, ylim=ylim1, xlabel=xlabel,
            ylabel="ID (TwoNN)")
    ax1.legend(loc="upper left", frameon=False)

    # --- Right: classifier metric vs shuffled ID ---
    ax2.errorbar(ids_shuf, means, xerr=ids_shuf_std,
                 yerr=[means - mins, maxs - means], **style)
    for x, y, lab in zip(ids_shuf, means, labels):
        ax2.annotate(lab, (x, y), fontsize=label_fontsize,
                     xytext=(4, 4), textcoords="offset points")
    y_pad2 = max(0.05 * (maxs.max() - mins.min()), 0.005)
    ax2.set(xlim=xlim,
            ylim=(max(0.0, mins.min() - y_pad2), min(1.0, maxs.max() + y_pad2)),
            xlabel=xlabel, ylabel=ylabel)

    fig.tight_layout()

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        date_str = datetime.today().strftime("%Y-%m-%d")
        save_path = os.path.join(
            output_dir,
            f"{date_str}_{prefix}_id_and_{metric}_vs_id_shuffled.svg",
        )
        fig.savefig(save_path, bbox_inches="tight")
        print(f"Image saved in {save_path}")

    plt.show()
    return fig, (ax1, ax2)



def check_feature_columns(feature_configs, df):
    """Raise if a feature of any set is missing from df."""
    required = {f for _, feats in feature_configs for f in feats}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"These feature columns are missing from the feature table: {missing}")


def mlp_splits(X, y, stratify, random_states, labels, test_size=0.2):
    """Fit a new MLP (3 x 100, SGD, early stopping) on each stratified split.
    Returns the per-split scores and the test-set confusion counts summed over
    the splits (rows: true class, columns: predicted, in the order of labels)."""
    scores = {k: [] for k in ("val", "test_accuracy", "f1_macro", "balanced_accuracy")}
    cm_counts = np.zeros((len(labels), len(labels)), dtype=int)

    for rs in random_states:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=rs, stratify=stratify)
        mlp = MLPClassifier(hidden_layer_sizes=(100, 100, 100), solver="sgd",
                            early_stopping=True, max_iter=3000, validation_fraction=0.2)
        mlp.fit(X_train, y_train)
        y_pred = mlp.predict(X_test)

        scores["val"].append(np.max(mlp.validation_scores_))
        scores["test_accuracy"].append(accuracy_score(y_test, y_pred))
        scores["f1_macro"].append(f1_score(y_test, y_pred, average="macro", zero_division=0))
        scores["balanced_accuracy"].append(balanced_accuracy_score(y_test, y_pred))
        cm_counts += confusion_matrix(y_test, y_pred, labels=labels)

    return {k: np.asarray(v) for k, v in scores.items()}, cm_counts


def evaluate_feature_set(group, X, y, stratify, random_states, labels):
    """TwoNN ID (original and shuffled) and MLP scores of one feature set.
    Returns the result dict used by plot_id_summary and the pooled confusion counts."""
    intrinsic_dim = intrinsic_dim_twonn(X)
    intrinsic_dim_shuf, intrinsic_dim_shuf_std = intrinsic_dim_twonn_shuffled(X)
    scores, cm_counts = mlp_splits(X, y, stratify, random_states, labels)

    result = {
        "group": group,
        "intrinsic_dim": intrinsic_dim,
        "intrinsic_dim_shuffled": intrinsic_dim_shuf,
        "intrinsic_dim_shuffled_std": intrinsic_dim_shuf_std,
        # 1 = no redundancy, <1 = shared structure between features
        "id_ratio": intrinsic_dim / intrinsic_dim_shuf,
        "n_features": X.shape[1],
        # "scores" are the best validation scores of the splits
        "scores": scores["val"],
        "score_mean": scores["val"].mean(),
        "score_std": scores["val"].std(),
    }
    for key in ("test_accuracy", "f1_macro", "balanced_accuracy"):
        result[f"{key}_scores"] = scores[key]
        result[f"{key}_mean"] = scores[key].mean()
        result[f"{key}_std"] = scores[key].std()
    return result, cm_counts


def format_result(r):
    """One summary line per feature set."""
    return (
        f"{r['group']:22s} "
        f"ID={r['intrinsic_dim']:.2f}, "
        f"ID_shuf={r['intrinsic_dim_shuffled']:.2f} ± {r['intrinsic_dim_shuffled_std']:.2f}, "
        f"ratio={r['id_ratio']:.2f}, "
        f"val_acc={r['score_mean']:.3f} ± {r['score_std']:.3f}, "
        f"test_acc={r['test_accuracy_mean']:.3f} ± {r['test_accuracy_std']:.3f}, "
        f"test_F1_macro={r['f1_macro_mean']:.3f} ± {r['f1_macro_std']:.3f}, "
        f"test_bal_acc={r['balanced_accuracy_mean']:.3f} ± {r['balanced_accuracy_std']:.3f} "
        f"(n={len(r['scores'])})"
    )


def plot_confusion_percent(cm_counts, class_names, title, output_dir, class_order=None, figsize=(7, 6)):
    """Confusion matrix in % of the true class (diagonal = % correctly predicted),
    saved as <date>_MLP_confusion_<title>.svg. class_order: optional index order of the classes. Returns the path."""

    if class_order is not None:
        cm_counts = cm_counts[np.ix_(class_order, class_order)]
        class_names = np.asarray(class_names)[class_order]
        
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_pct = 100 * cm_counts / np.where(row_sums == 0, 1, row_sums)

    fig, ax = plt.subplots(figsize=figsize)
    ConfusionMatrixDisplay(cm_pct, display_labels=class_names).plot(
        ax=ax, cmap=plt.cm.Blues, xticks_rotation=90, values_format=".0f", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()

    save_svg = os.path.join(
        output_dir, f"{datetime.today().strftime('%Y-%m-%d')}_MLP_confusion_{title}.svg")
    fig.savefig(save_svg, format="svg", bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return save_svg

