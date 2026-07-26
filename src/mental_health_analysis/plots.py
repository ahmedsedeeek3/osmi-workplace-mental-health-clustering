from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[2] / ".matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


COLORS = ["#124E78", "#F28E2B", "#59A14F", "#E15759", "#B07AA1", "#76B7B2"]


def configure() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 240,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_missingness(missingness: pd.DataFrame, path: Path) -> None:
    shown = missingness.head(18).sort_values("missing_share")
    shown = shown.assign(
        feature=shown["feature"].map(
            lambda text: text if len(text) <= 58 else text[:55].rstrip() + "..."
        )
    )
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    ax.barh(shown["feature"], shown["missing_share"] * 100, color="#124E78")
    ax.set_xlabel("Missing responses (%)")
    ax.set_ylabel("")
    ax.set_title("Most incomplete survey questions before cohort filtering")
    ax.set_xlim(0, 100)
    fig.subplots_adjust(left=0.46, right=0.97, top=0.90, bottom=0.12)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_model_comparison(metrics: pd.DataFrame, selected_k: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    sns.lineplot(
        data=metrics,
        x="k",
        y="silhouette",
        hue="algorithm",
        marker="o",
        ax=axes[0],
        palette=COLORS[:3],
    )
    axes[0].axvline(selected_k, color="#333333", linestyle="--", linewidth=1)
    axes[0].set_title("Cluster cohesion and separation")
    axes[0].set_ylabel("Silhouette score (higher is better)")
    axes[0].legend(title="")

    kmeans = metrics.loc[metrics["algorithm"].eq("k-means")]
    axes[1].plot(kmeans["k"], kmeans["inertia"], marker="o", color="#124E78")
    axes[1].axvline(selected_k, color="#333333", linestyle="--", linewidth=1)
    axes[1].set_title("K-means elbow diagnostic")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Within-cluster sum of squares")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_pca_projection(
    projection: np.ndarray, labels: np.ndarray, explained: np.ndarray, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for cluster in np.unique(labels):
        mask = labels == cluster
        ax.scatter(
            projection[mask, 0],
            projection[mask, 1],
            s=24,
            alpha=0.65,
            color=COLORS[int(cluster) % len(COLORS)],
            label=f"Cluster {cluster + 1} (n={mask.sum()})",
            edgecolor="none",
        )
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)")
    ax.set_title("Participant clusters in the first two principal components")
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_profile_heatmap(profile: pd.DataFrame, path: Path) -> None:
    labels = {
        "benefits": "Employer provides benefits",
        "care_options": "Knows care options",
        "formal_discussion": "Formal MH discussion",
        "resources": "Employer provides resources",
        "anonymity": "Anonymity protected",
        "mh_consequence": "No expected disclosure harm",
        "coworker_comfort": "Comfortable with coworkers",
        "supervisor_comfort": "Comfortable with supervisor",
        "health_parity": "Employer treats MH equally",
        "observed_consequence": "No observed negative outcome",
        "career_harm": "No expected career harm",
        "coworker_stigma": "No expected coworker stigma",
        "family_history": "Family history",
        "past_disorder": "Past mental-health disorder",
        "current_disorder": "Current mental-health disorder",
        "diagnosed": "Professionally diagnosed",
        "treatment": "Sought professional treatment",
    }
    shown = profile.loc[[key for key in labels if key in profile.index]].copy()
    shown.index = [labels[index] for index in shown.index]
    shown.columns = [f"Cluster {int(column) + 1}" for column in shown.columns]
    fig, ax = plt.subplots(figsize=(7.7, 7.2))
    sns.heatmap(
        shown * 100,
        annot=True,
        fmt=".0f",
        cmap="RdYlGn",
        center=50,
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Respondents (%)"},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Cluster profiles: selected response indicators")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_cluster_sizes(labels: np.ndarray, path: Path) -> None:
    counts = pd.Series(labels).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    bars = ax.bar(
        [f"Cluster {index + 1}" for index in counts.index],
        counts.values,
        color=COLORS[: len(counts)],
    )
    ax.bar_label(bars, labels=[f"{value} ({value / counts.sum():.1%})" for value in counts])
    ax.set_ylabel("Participants")
    ax.set_title("Cluster sizes")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_cohort_overview(data: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
    sns.histplot(data=data, x="age_clean", bins=22, color="#124E78", ax=axes[0])
    axes[0].set_title("Age distribution")
    axes[0].set_xlabel("Age (valid range: 18-80)")
    axes[0].set_ylabel("Participants")

    gender = data["gender_group"].value_counts().sort_values()
    axes[1].barh(gender.index, gender.values, color="#59A14F")
    axes[1].set_title("Normalized gender responses")
    axes[1].set_xlabel("Participants")
    axes[1].set_ylabel("")

    countries = data["country"].value_counts().head(8).sort_values()
    axes[2].barh(countries.index, countries.values, color="#F28E2B")
    axes[2].set_title("Most represented countries")
    axes[2].set_xlabel("Participants")
    axes[2].set_ylabel("")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_mds_projection(
    projection: np.ndarray, labels: np.ndarray, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for cluster in np.unique(labels):
        mask = labels == cluster
        ax.scatter(
            projection[mask, 0],
            projection[mask, 1],
            s=26,
            alpha=0.68,
            color=COLORS[int(cluster) % len(COLORS)],
            label=f"Cluster {cluster + 1} (sample n={mask.sum()})",
            edgecolor="none",
        )
    ax.set_xlabel("MDS dimension 1")
    ax.set_ylabel("MDS dimension 2")
    ax.set_title("Metric MDS sensitivity view (balanced sample)")
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
