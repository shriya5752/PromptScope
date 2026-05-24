import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

PALETTE = {
    "bg":       "#0f0f13",
    "surface":  "#1a1a24",
    "accent1":  "#7c6af7",
    "accent2":  "#3ecfb2",
    "accent3":  "#f76c6c",
    "text":     "#e8e6f0",
    "muted":    "#6b6880",
}

def _apply_base_style(fig, ax_list):
    fig.patch.set_facecolor(PALETTE["bg"])
    for ax in ax_list:
        ax.set_facecolor(PALETTE["surface"])
        ax.tick_params(colors=PALETTE["text"], labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["muted"])

def plot_similarity_heatmaps(results: dict, labels: dict, out_dir: Path):
    tasks = list(results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle("Output similarity across prompt variants", color=PALETTE["text"],
                 fontsize=13, fontweight="bold", y=1.01)

    cmap = sns.diverging_palette(260, 170, s=80, l=45, as_cmap=True)

    for ax, task in zip(axes, tasks):
        mat = np.array(results[task]["similarity_matrix"])
        task_labels = labels[task]
        sns.heatmap(mat, ax=ax, cmap=cmap, vmin=0.5, vmax=1.0,
                    xticklabels=task_labels, yticklabels=task_labels,
                    linewidths=0.5, linecolor=PALETTE["bg"],
                    annot=True, fmt=".2f", annot_kws={"size": 8, "color": PALETTE["text"]},
                    cbar_kws={"shrink": 0.8})
        ax.set_facecolor(PALETTE["surface"])
        ax.set_title(task.capitalize(), color=PALETTE["text"], fontsize=11, pad=8)
        ax.tick_params(colors=PALETTE["muted"], labelsize=7.5, rotation=30)
        ax.xaxis.set_tick_params(rotation=30)
        ax.yaxis.set_tick_params(rotation=0)
        ax.collections[0].colorbar.ax.tick_params(colors=PALETTE["muted"], labelsize=8)
        ax.collections[0].colorbar.ax.yaxis.label.set_color(PALETTE["muted"])

    plt.tight_layout()
    path = out_dir / "heatmap_similarity.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  Saved: {path}")

def plot_radar(results: dict, out_dir: Path):
    tasks = list(results.keys())
    metrics_keys = ["mean_similarity", "robustness_index"]
    metric_labels = ["Mean similarity", "Robustness index"]
    # Normalize sentiment_std (inverted: lower = better)
    all_data = {
        t: [
            results[t]["mean_similarity"],
            results[t]["robustness_index"],
            1 - results[t]["sentiment_std"],  # invert so higher = more stable
        ]
        for t in tasks
    }
    metric_labels = ["Mean similarity", "Robustness index", "Sentiment stability"]

    N = len(metric_labels)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 5.5), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])

    colors = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"]]
    for (task, vals), color in zip(all_data.items(), colors):
        vals_plot = vals + vals[:1]
        ax.plot(angles, vals_plot, linewidth=2, color=color, label=task.capitalize())
        ax.fill(angles, vals_plot, alpha=0.15, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, color=PALETTE["text"], size=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], color=PALETTE["muted"], size=7)
    ax.grid(color=PALETTE["muted"], alpha=0.3)
    ax.spines["polar"].set_color(PALETTE["muted"])
    ax.tick_params(colors=PALETTE["muted"])
    ax.set_title("Task robustness comparison", color=PALETTE["text"],
                 fontsize=12, fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1),
              framealpha=0, labelcolor=PALETTE["text"], fontsize=9)

    path = out_dir / "radar_robustness.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  Saved: {path}")

def plot_sentiment_bars(results: dict, labels: dict, out_dir: Path):
    tasks = list(results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle("Sentiment score per variant (VADER compound)", color=PALETTE["text"],
                 fontsize=13, fontweight="bold", y=1.01)

    colors = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"]]

    for ax, task, color in zip(axes, tasks, colors):
        sentiments = results[task]["sentiments"]
        task_labels = labels[task]
        x_pos = range(len(task_labels))
        bars = ax.bar(x_pos, sentiments, color=color, alpha=0.8,
                      edgecolor=PALETTE["bg"], linewidth=0.5)
        ax.set_xticks(list(x_pos))
        ax.axhline(0, color=PALETTE["muted"], linewidth=0.8, linestyle="--")
        ax.set_facecolor(PALETTE["surface"])
        ax.set_ylim(-1, 1)
        ax.set_title(task.capitalize(), color=PALETTE["text"], fontsize=11, pad=8)
        ax.tick_params(colors=PALETTE["muted"], labelsize=8)
        ax.set_xticklabels(task_labels, rotation=25, ha="right", color=PALETTE["text"], fontsize=8)
        ax.set_ylabel("Compound score", color=PALETTE["muted"], fontsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["muted"])
        std = results[task]["sentiment_std"]
        ax.set_xlabel(f"Sensitivity σ = {std:.3f}", color=PALETTE["muted"], fontsize=8)

    plt.tight_layout()
    path = out_dir / "bar_sentiment.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  Saved: {path}")

def generate_all(results, labels, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    print("\n[Visualize] Generating charts...")
    plot_similarity_heatmaps(results, labels, out_dir)
    plot_radar(results, out_dir)
    plot_sentiment_bars(results, labels, out_dir)
    print("[Visualize] Done.")