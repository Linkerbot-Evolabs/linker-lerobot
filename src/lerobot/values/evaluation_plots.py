# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""Best-effort PNG plots for RECAP value evaluation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.values.evaluation import DatasetEvaluation, episode_bounds

log = logging.getLogger(__name__)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e1e0d9"
BLUE = "#2a78d6"
ORANGE = "#eb6834"


def _style_axes(ax) -> None:
    fig = ax.figure
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def _relative(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


def _select_episodes(evaluation: DatasetEvaluation, max_episodes: int) -> tuple[list[dict], int]:
    episodes = list(evaluation.metrics.episodes)
    if max_episodes <= 0 or len(episodes) <= max_episodes:
        return sorted(episodes, key=lambda episode: episode["episode_index"]), 0
    worst = sorted(episodes, key=lambda episode: (-episode["mae"], episode["episode_index"]))[:max_episodes]
    return sorted(worst, key=lambda episode: episode["episode_index"]), len(episodes) - len(worst)


def _episode_arrays(evaluation: DatasetEvaluation, episode_index: int):
    start, end = episode_bounds(evaluation.identities, episode_index)
    return (
        evaluation.identities["frame_index"][start:end],
        evaluation.values[start:end],
        evaluation.targets[start:end],
    )


def _plot_episode(plt, evaluation: DatasetEvaluation, episode: dict, path: Path) -> None:
    frames, values, targets = _episode_arrays(evaluation, episode["episode_index"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    if len(frames) == 1:
        ax.scatter(frames, values, color=BLUE, s=28, label="V (pred)", zorder=3)
        ax.scatter(frames, targets, color=ORANGE, s=28, marker="^", label="y_t (target)", zorder=3)
    else:
        ax.plot(frames, values, color=BLUE, linewidth=2, label="V (pred)")
        ax.plot(frames, targets, color=ORANGE, linewidth=2, linestyle="--", label="y_t (target)")
    ax.axhline(0.0, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
    ax.set_title(
        f"episode {episode['episode_index']} | {episode['task']} | "
        f"success={'yes' if episode['success'] else 'no'} | "
        f"MAE={episode['mae']:.3f} RMSE={episode['rmse']:.3f}"
    )
    ax.set_xlabel("frame")
    ax.set_ylabel("value")
    ax.legend(frameon=False, loc="best")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _plot_scatter(plt, evaluation: DatasetEvaluation, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(
        evaluation.targets,
        evaluation.values,
        s=16,
        alpha=0.45,
        color=BLUE,
        edgecolors="none",
        rasterized=True,
    )
    low = float(min(evaluation.targets.min(), evaluation.values.min()))
    high = float(max(evaluation.targets.max(), evaluation.values.max()))
    ax.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle=":")
    overall = evaluation.metrics.overall
    correlation = overall["pearson"]
    correlation_text = "n/a" if correlation is None else f"{correlation:.3f}"
    ax.set_title(
        f"{evaluation.name}: V vs y_t | frames={overall['frames']} | "
        f"MAE={overall['mae']:.3f} | r={correlation_text}"
    )
    ax.set_xlabel("y_t (target)")
    ax.set_ylabel("V (pred)")
    ax.set_aspect("equal", adjustable="box")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _plot_comparison_scatter(plt, evaluations: dict[str, DatasetEvaluation], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    test = evaluations["test"]
    train = evaluations["train"]
    ax.scatter(
        test.targets,
        test.values,
        s=16,
        alpha=0.45,
        color=BLUE,
        marker="o",
        edgecolors="none",
        label="test",
        rasterized=True,
    )
    ax.scatter(
        train.targets,
        train.values,
        s=16,
        alpha=0.45,
        color=ORANGE,
        marker="^",
        edgecolors="none",
        label="train",
        rasterized=True,
    )
    low = float(
        min(
            test.targets.min(),
            test.values.min(),
            train.targets.min(),
            train.values.min(),
        )
    )
    high = float(
        max(
            test.targets.max(),
            test.values.max(),
            train.targets.max(),
            train.values.max(),
        )
    )
    ax.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle=":")
    ax.set_title("V vs y_t: train and test")
    ax.set_xlabel("y_t (target)")
    ax.set_ylabel("V (pred)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="best")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _plot_comparison_metrics(plt, comparison: dict[str, Any], path: Path) -> None:
    labels = list(comparison["common_tasks"]) + ["overall"]
    if len(labels) == 1:
        return
    blocks = [comparison["tasks"][task] for task in comparison["common_tasks"]]
    blocks.append(comparison["overall"])
    metrics = (
        ("MAE (lower is better)", "mae"),
        ("RMSE (lower is better)", "rmse"),
        ("Pearson (higher is better)", "pearson"),
        ("Terminal error (lower is better)", "terminal_error_mean"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(17.2, 4.2))
    x = np.arange(len(labels))
    width = 0.38
    legend_handles = []
    for ax, (title, key) in zip(axes, metrics, strict=True):
        train_values = [block[key]["train"] for block in blocks]
        test_values = [block[key]["test"] for block in blocks]
        train_values = [np.nan if value is None else value for value in train_values]
        test_values = [np.nan if value is None else value for value in test_values]
        train_bars = ax.bar(x - width / 2, train_values, width, color=ORANGE)
        test_bars = ax.bar(x + width / 2, test_values, width, color=BLUE)
        if not legend_handles:
            legend_handles = [train_bars, test_bars]
        if all(np.isnan(value) for value in train_values + test_values):
            ax.text(
                0.5,
                0.5,
                "undefined\n(constant predictions)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=MUTED,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([label[:16] for label in labels], rotation=20, ha="right")
        ax.set_title(title)
        _style_axes(ax)
    fig.legend(
        legend_handles,
        ["train", "test"],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def save_value_plots(
    evaluations: dict[str, DatasetEvaluation],
    comparison: dict[str, Any] | None,
    output_dir: Path,
    *,
    max_episodes: int,
) -> dict[str, Any]:
    """Write plots without making matplotlib a runtime requirement."""
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception as exc:
        log.warning(
            "matplotlib is not usable; skipping value evaluation plots: %s. "
            "Install or repair with: pip install 'linker-lerobot[matplotlib-dep]'",
            exc,
        )
        return {"status": "skipped", "reason": f"matplotlib unavailable: {exc}", "files": []}

    files: list[str] = []
    try:
        for name, evaluation in evaluations.items():
            split_dir = output_dir / "plots" / name
            split_dir.mkdir(parents=True, exist_ok=True)
            scatter_path = split_dir / "value_vs_target.png"
            _plot_scatter(plt, evaluation, scatter_path)
            files.append(_relative(scatter_path, output_dir))

            selected, skipped = _select_episodes(evaluation, max_episodes)
            if skipped:
                log.info(
                    "[%s] plotting the %d worst-MAE episodes; skipped %d (output.plot_max_episodes=%d)",
                    name,
                    len(selected),
                    skipped,
                    max_episodes,
                )
            for episode in selected:
                path = split_dir / f"episode_{episode['episode_index']:06d}.png"
                _plot_episode(plt, evaluation, episode, path)
                files.append(_relative(path, output_dir))

        if comparison is not None and "test" in evaluations and "train" in evaluations:
            comparison_scatter = output_dir / "plots" / "comparison_value_vs_target.png"
            _plot_comparison_scatter(plt, evaluations, comparison_scatter)
            files.append(_relative(comparison_scatter, output_dir))
            comparison_metrics = output_dir / "plots" / "comparison_metrics.png"
            _plot_comparison_metrics(plt, comparison, comparison_metrics)
            if comparison_metrics.is_file():
                files.append(_relative(comparison_metrics, output_dir))
            if not comparison["common_tasks"]:
                log.warning("No common task names; skipping comparison metric bars.")
    except Exception as exc:  # plots are auxiliary; never fail the report
        log.warning("Value evaluation plotting failed: %s", exc)
        return {"status": f"failed: {exc}", "files": files}

    return {"status": "ok", "files": files}
