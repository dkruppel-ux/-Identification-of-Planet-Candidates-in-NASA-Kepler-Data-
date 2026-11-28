"""Reproduce the evaluation, figures and candidate ranking from a Kepler KOI CSV."""
import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "data" / "kepler_cumulative_snapshot.csv"
SNAPSHOT_SHA256 = "cdd4f011612205317ccebf479bd72b1036eaeec1e64132473ce8e04ce9b6e9e4"
RESULT_FILES = (
    "test_top100.csv",
    "validation_by_fold.csv",
    "feature_ablation_by_fold.csv",
    "kepler_follow_up_top100.csv",
)

FEATURES = ["koi_depth", "koi_duration", "koi_model_snr"]
LABEL = "koi_disposition"
TARGET = "is_confirmed"
BUDGET = 100
FEATURE_SETS = {
    "All three": FEATURES,
    "Without depth": ["koi_duration", "koi_model_snr"],
    "Without duration": ["koi_depth", "koi_model_snr"],
    "Without signal-to-noise": ["koi_depth", "koi_duration"],
}
MODELS = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, random_state=42
    ),
}
COLORS = {
    "Random forest": "#17647a",
    "Logistic regression": "#75628b",
    "Signal-to-noise ratio": "#b66535",
    "Random selection (expected)": "#555a61",
}


def rank(frame, column):
    return frame.sort_values([column, "kepoi_name"], ascending=[False, True])


def score(model, frame):
    return model.predict_proba(frame[FEATURES])[:, 1]


def draw_figures(rankings, test, folds, figures):
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "axes.axisbelow": True,
    })
    figures.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 2.48), layout="constrained")
    count = np.arange(1, 301)
    for name, ranked in rankings.items():
        ax.plot(count, ranked[TARGET].iloc[:300].cumsum(), color=COLORS[name],
                lw=2, label=name)
    name = "Random selection (expected)"
    ax.plot(count, count * test[TARGET].mean(), color=COLORS[name], lw=1.5,
            linestyle="--", label=name)
    ax.axvline(BUDGET, color="#727272", lw=1, linestyle=":")
    ax.text(BUDGET + 4, 0.94, "Review limit", transform=ax.get_xaxis_transform(),
            va="top", color="#565656", fontsize=9)
    ax.set(xlabel="Signals reviewed", ylabel="Confirmed planets", xlim=(0, 300), ylim=(0, None))
    ax.grid(axis="y", color="#e1e4e6")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(figures / "cumulative_yield.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 2.25), layout="constrained")
    for name in ("Random forest", "Logistic regression", "Random selection (expected)"):
        ax.plot(folds.index, folds[name], label=name, color=COLORS[name],
                marker="o" if name in MODELS else None,
                linestyle="-" if name in MODELS else "--", lw=1.6)
    ax.set(xlabel="Validation fold", ylabel="Confirmed planets in top 100",
           xticks=folds.index, ylim=(0, 100))
    ax.grid(axis="y", color="#e1e4e6")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(figures / "validation_by_fold.pdf")
    plt.close(fig)


def draw_diagnostics(test, counts, ablation, eligible, shortlist, figures):
    confirmed = "#17647a"
    false_positive = "#ae6036"
    grid_color = "#e1e4e6"

    fig, ax = plt.subplots(figsize=(6.5, 1.34), layout="constrained")
    ordered = sorted(counts, key=counts.get, reverse=True)
    labels = {
        "Random forest": "Random forest",
        "Random selection (expected)": "Random (expected)",
        "Logistic regression": "Logistic regression",
        "Signal-to-noise ratio": "Signal-to-noise ranking",
    }
    for i, method in enumerate(ordered):
        value = counts[method]
        ax.barh(i, value, height=0.57,
                color=confirmed if method == "Random forest" else "#9ca7ad")
        ax.text(value + 2, i, f"{value:.1f}" if method.startswith("Random selection")
                else f"{value:.0f}", va="center", fontsize=9.5,
                fontweight="bold" if method == "Random forest" else "normal")
    ax.set(yticks=range(len(ordered)), yticklabels=[labels[name] for name in ordered],
           xlim=(0, 100), xticks=[0, 25, 50, 75, 100])
    ax.invert_yaxis()
    ax.tick_params(axis="both", length=0, labelsize=9)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.grid(axis="x", color=grid_color)
    fig.savefig(figures / "first_page_result.pdf")
    fig.savefig(figures / "first_page_result.png", dpi=200, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.35), layout="constrained",
                             sharey=True)
    for ax, feature, label in zip(
        axes, FEATURES, ["Depth (ppm)", "Duration (h)", "Signal-to-noise"]
    ):
        for target, color, name in [
            (1, confirmed, "Confirmed"), (0, false_positive, "False positive")
        ]:
            values = np.sort(test.loc[test[TARGET] == target, feature].to_numpy())
            fraction = np.arange(1, len(values) + 1) / len(values)
            ax.step(values, fraction, where="post", color=color, label=name)
        ax.set(xscale="log", xlabel=label, ylim=(0, 1.02))
        ax.grid(axis="y", color=grid_color)
    axes[0].set_ylabel("Cumulative fraction")
    axes[2].legend(loc="lower right", frameon=False, fontsize=7.5)
    fig.savefig(figures / "feature_distributions.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 2.55), layout="constrained")
    names = list(counts)
    positives = np.array(list(counts.values()))
    negatives = BUDGET - positives
    ax.barh(names, positives, color=confirmed, label="Confirmed")
    ax.barh(names, negatives, left=positives, color="#e0e3e6", label="False positive")
    for i, (positive, negative) in enumerate(zip(positives, negatives)):
        ax.text(positive / 2, i, f"{positive:g}" if i < 3 else f"{positive:.1f}",
                va="center", ha="center", color="white", fontsize=8.5)
        ax.text(positive + negative / 2, i,
                f"{negative:g}" if i < 3 else f"{negative:.1f}",
                va="center", ha="center", fontsize=9)
    ax.invert_yaxis()
    ax.set(xlabel="Review slots", xlim=(0, BUDGET))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False, fontsize=8)
    fig.savefig(figures / "review_slot_composition.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 2.65), layout="constrained")
    for i, name in enumerate(FEATURE_SETS):
        fold_values = ablation[name]
        ax.plot([fold_values.min(), fold_values.max()], [i, i], color="#7a868d")
        ax.scatter(fold_values, np.full(len(fold_values), i), s=24,
                   facecolors="white", edgecolors="#687782", zorder=2)
        mean = fold_values.mean()
        ax.scatter(mean, i, color=confirmed, marker="D", s=42, zorder=3)
        ax.text(fold_values.max() + 2, i, f"{mean:.1f}", va="center", fontsize=9)
    ax.axvline(ablation["Random selection (expected)"].mean(), color="#555a61",
               ls="--", lw=1, label="Mean random expectation")
    ax.set(yticks=range(len(FEATURE_SETS)), yticklabels=list(FEATURE_SETS),
           xlim=(0, BUDGET), xlabel="Confirmed planets in top 100")
    ax.invert_yaxis()
    ax.grid(axis="x", color=grid_color)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, fontsize=8)
    fig.savefig(figures / "feature_ablation.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 2.45), layout="constrained")
    remaining = eligible.drop(index=shortlist.index)
    ax.scatter(remaining["koi_model_snr"], remaining["follow_up_score"], s=8,
               color="#858d95", alpha=0.55, linewidths=0, label="Other scored candidates")
    ax.scatter(shortlist["koi_model_snr"], shortlist["follow_up_score"], s=14,
               color=confirmed, linewidths=0, label="Top 100 by forest score")
    ax.set_xscale("symlog", linthresh=1)
    ax.set(xlabel="Transit signal-to-noise ratio", xlim=(0, None),
           ylabel="Follow-up score", ylim=(0, 1.02))
    ax.grid(axis="y", color=grid_color)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.savefig(figures / "candidate_priority.pdf")
    plt.close(fig)


def verify_results(output):
    """Compare the rerun with the published tables and shortlist."""
    for name in RESULT_FILES:
        expected = pd.read_csv(ROOT / "results" / name)
        actual = pd.read_csv(output / name)
        try:
            pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-10, check_exact=False)
        except AssertionError as error:
            raise SystemExit(f"Verification failed for {name}:\n{error}") from error
        print(f"Matched {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=SNAPSHOT,
                        help="Kepler archive CSV, defaults to the packaged snapshot")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "reproduced" / "figures")
    parser.add_argument("--verify", action="store_true",
                        help="Compare the bundled snapshot rerun with the published results")
    args = parser.parse_args()

    if args.verify and hashlib.sha256(args.csv.read_bytes()).hexdigest() != SNAPSHOT_SHA256:
        parser.error("--verify requires the CSV snapshot included in this repository.")
    if args.output.resolve() == ROOT / "results" or args.figures.resolve() == ROOT / "figures":
        parser.error("Choose an output folder outside the published results and figures folders.")

    source = pd.read_csv(args.csv, comment="#")
    labeled = source[source[LABEL].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
    complete = labeled.dropna(subset=FEATURES).copy()
    complete[TARGET] = (complete[LABEL] == "CONFIRMED").astype(int)
    train_idx, test_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=42
    ).split(complete, groups=complete["kepid"]))
    train = complete.iloc[train_idx]
    test = complete.iloc[test_idx].copy()
    assert set(train["kepid"]).isdisjoint(test["kepid"])

    fold_results = []
    ablation_results = []
    for fit_idx, val_idx in GroupKFold(n_splits=5).split(train, groups=train["kepid"]):
        fit = train.iloc[fit_idx]
        val = train.iloc[val_idx].copy()
        row = {"Random selection (expected)": BUDGET * val[TARGET].mean()}
        for name, prototype in MODELS.items():
            model = clone(prototype).fit(fit[FEATURES], fit[TARGET])
            val["score"] = score(model, val)
            row[name] = rank(val, "score").head(BUDGET)[TARGET].sum()
        fold_results.append(row)
        reduced_row = {
            "All three": row["Random forest"],
            "Random selection (expected)": row["Random selection (expected)"],
        }
        for name, inputs in list(FEATURE_SETS.items())[1:]:
            model = clone(MODELS["Random forest"]).fit(fit[inputs], fit[TARGET])
            val["score"] = model.predict_proba(val[inputs])[:, 1]
            reduced_row[name] = rank(val, "score").head(BUDGET)[TARGET].sum()
        ablation_results.append(reduced_row)
    folds = pd.DataFrame(fold_results, index=pd.Index(range(1, 6), name="Fold"))

    ablation = pd.DataFrame(ablation_results, index=folds.index)

    rankings = {}
    for name in ("Random forest", "Logistic regression"):
        model = clone(MODELS[name]).fit(train[FEATURES], train[TARGET])
        test[name] = score(model, test)
        rankings[name] = rank(test, name)
    rankings["Signal-to-noise ratio"] = rank(test, "koi_model_snr")
    counts = {name: ranked.head(BUDGET)[TARGET].sum() for name, ranked in rankings.items()}
    counts["Random selection (expected)"] = BUDGET * test[TARGET].mean()

    candidates = source[source[LABEL] == "CANDIDATE"]
    eligible = candidates.dropna(subset=FEATURES).copy()
    forest = clone(MODELS["Random forest"]).fit(complete[FEATURES], complete[TARGET])
    eligible["follow_up_score"] = score(forest, eligible)
    shortlist = rank(eligible, "follow_up_score").head(BUDGET)[
        ["kepoi_name", "kepid", *FEATURES, "follow_up_score"]
    ].copy()
    shortlist.insert(0, "rank", range(1, len(shortlist) + 1))

    args.output.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.output / "validation_by_fold.csv")
    pd.Series(counts, name="Confirmed planets in top 100").to_csv(args.output / "test_top100.csv")
    shortlist.to_csv(args.output / "kepler_follow_up_top100.csv", index=False)
    ablation.to_csv(args.output / "feature_ablation_by_fold.csv")
    draw_figures(rankings, test, folds, args.figures)
    draw_diagnostics(test, counts, ablation, eligible, shortlist, args.figures)
    print("Test feature medians by class:")
    print(test.groupby(LABEL)[FEATURES].median())
    print("Ablation means and ranges:")
    print(ablation.agg(["mean", "min", "max"]).round(2).to_string())
    print("Shortlist signal-to-noise quantiles:")
    print(shortlist["koi_model_snr"].quantile([0, 0.25, 0.5, 0.75, 1]))
    snr_top = rank(eligible, "koi_model_snr").head(BUDGET)
    print("Candidate shortlist overlap with signal-to-noise:", len(snr_top.index.intersection(shortlist.index)))
    print(source[LABEL].value_counts())
    print(f"Complete labeled rows: {len(complete)}")
    print(pd.DataFrame({"Training": train[LABEL].value_counts(), "Test": test[LABEL].value_counts()}))
    print(folds.round(1))
    print(pd.Series(counts).round(2))
    print(f"Scored candidates: {len(eligible)} of {len(candidates)}")
    if args.verify:
        verify_results(args.output)


if __name__ == "__main__":
    main()
