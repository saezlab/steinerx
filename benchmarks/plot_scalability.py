"""Render publication-grade scalability plots from run_scalability.py artifacts.

Usage:
    python benchmarks/plot_scalability.py <results_dir>
    python benchmarks/plot_scalability.py --latest
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

# Ensure headless rendering and writable font/config cache before importing matplotlib.
os.environ.setdefault("MPLBACKEND", "Agg")
if "MPLCONFIGDIR" not in os.environ:
    default_mpl = Path.home() / ".matplotlib"
    if not (default_mpl.exists() and os.access(default_mpl, os.W_OK)):
        mpl_tmp = Path(tempfile.gettempdir()) / f"steinerx-mpl-{os.getuid()}"
        mpl_tmp.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_tmp)

import numpy as np

from compare_full_solve import PROJECT_DIR

# Okabe-Ito colorblind-safe palette
BACKEND_STYLE: dict[str, dict[str, Any]] = {
    "pcst_fast_cpp": {
        "label": "pcst_fast (C++)",
        "color": "#334155",
        "marker": "s",
        "linestyle": "--",
        "linewidth": 2.0,
        "zorder": 3,
    },
    "pcst_fast_py": {
        "label": "pcst_fast (Python)",
        "color": "#64748B",
        "marker": "D",
        "linestyle": ":",
        "linewidth": 1.8,
        "zorder": 2,
    },
    "steinerx_rust": {
        "label": "SteinerX (Rust)",
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
        "linewidth": 2.3,
        "zorder": 5,
    },
    "steinerx_py_numpy": {
        "label": "SteinerX (Python NumPy)",
        "color": "#009E73",
        "marker": "^",
        "linestyle": "-.",
        "linewidth": 2.0,
        "zorder": 4,
    },
    "steinerx_py_labeled": {
        "label": "SteinerX (Python Labeled)",
        "color": "#E69F00",
        "marker": "v",
        "linestyle": (0, (4, 2)),
        "linewidth": 2.0,
        "zorder": 4,
    },
}

TOPOLOGY_TITLES = {
    "grid": "2D Grid",
    "ba": "Barabási–Albert (hubs)",
    "er": r"Erdős–Rényi ($\bar{d} = 6$)",
    "geometric": "2D Geometric k-NN (k = 6)",
    "clustered": "Clustered Bridges",
}

MODE_LABELS = {
    "unrooted": "Unrooted tree",
    "rooted": "Rooted tree",
    "forest_4": "4-tree forest",
    "forest_16": "16-tree forest",
}


def _import_matplotlib():
    try:
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required to render scalability plots.\n"
            "Run inside the Pixi bench environment (`pixi run -e bench plot-scalability ...`) "
            "or install optional dependencies (`pip install -e '.[bench]'`)."
        ) from exc
    return plt, mticker


def _configure_style(plt: Any) -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "grid.linestyle": "--",
        "axes.axisbelow": True,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "legend.framealpha": 0.95,
        "savefig.dpi": 300,
    })


def _provenance_footer(meta: dict[str, Any]) -> str:
    sx_sha = (meta.get("steinerx_git", {}).get("commit") or "unknown")[:8]
    ref_sha = (meta.get("pcst_fast_commit") or "unknown")[:8]
    cpu = meta.get("cpu") or meta.get("machine") or "unknown CPU"
    rustc = (meta.get("rustc_short") or "rustc").split("(")[0].strip()
    cxx = (meta.get("cxx") or "c++").split("(")[0].strip()
    runs = meta.get("runs", "?")
    parity = "100% exact parity" if meta.get("all_parity_passed") else "parity issues"
    return (
        f"SteinerX {sx_sha} vs pcst_fast {ref_sha}  ·  {cpu}  ·  "
        f"{rustc} vs {cxx} (-O3)  ·  {runs} alternating runs (median & IQR)  ·  {parity}"
    )


def _format_count(val: float, _pos: Any = None) -> str:
    if val >= 1e6:
        return f"{val / 1e6:g}M"
    if val >= 1e3:
        return f"{val / 1e3:g}k"
    return f"{val:g}"


def _format_ms(val: float, _pos: Any = None) -> str:
    if val >= 1000.0:
        return f"{val / 1000.0:g}s"
    if val >= 1.0:
        return f"{val:g}ms"
    return f"{val * 1000.0:g}µs"


def _save_fig(fig: Any, out_dir: Path, stem: str) -> list[Path]:
    paths = []
    for ext in ("png", "svg"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.18)
        paths.append(p)
    return paths


def _load_run(results_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta_path = results_dir / "metadata.json"
    summary_path = results_dir / "summary.json"
    if not meta_path.exists() or not summary_path.exists():
        raise SystemExit(f"Expected metadata.json and summary.json in {results_dir}")
    meta = json.loads(meta_path.read_text())
    summary = json.loads(summary_path.read_text())
    return meta, summary


def _plot_size_scaling(
    plt: Any, mticker: Any, meta: dict[str, Any], rows: list[dict[str, Any]], fig_dir: Path
) -> list[Path]:
    suite_rows = [r for r in rows if r["suite"] == "size"]
    if not suite_rows:
        return []

    topos = [t for t in ("grid", "ba", "er", "geometric") if any(r["topology"] == t for r in suite_rows)]
    backends = [
        b
        for b in ("pcst_fast_cpp", "pcst_fast_py", "steinerx_rust", "steinerx_py_numpy")
        if any(r["backend"] == b for r in suite_rows)
    ]

    ncols = len(topos)
    fig = plt.figure(figsize=(3.7 * ncols, 5.6))
    gs = fig.add_gridspec(2, ncols, height_ratios=[2.1, 1.05], hspace=0.14, wspace=0.22)

    legend_handles = []
    legend_labels = []
    seen_labels: set[str] = set()

    for col, topo in enumerate(topos):
        ax_top = fig.add_subplot(gs[0, col])
        ax_bot = fig.add_subplot(gs[1, col], sharex=ax_top)
        t_rows = [r for r in suite_rows if r["topology"] == topo]

        # Plot O(m log n) reference slope anchored at largest pcst_fast_cpp point
        cpp_pts = sorted(
            [r for r in t_rows if r["backend"] == "pcst_fast_cpp"], key=lambda x: x["edges"]
        )
        if len(cpp_pts) >= 2:
            xs = np.array([p["edges"] for p in cpp_pts], dtype=float)
            ns = np.array([p["nodes"] for p in cpp_pts], dtype=float)
            ys_ref = xs * np.log2(np.maximum(ns, 2.0))
            anchor_y = (cpp_pts[-1]["median_ns"] / 1e6) * 1.45
            guide_y = ys_ref * (anchor_y / ys_ref[-1])
            (h_guide,) = ax_top.plot(
                xs,
                guide_y,
                color="#94A3B8",
                linestyle=":",
                linewidth=1.3,
                zorder=1,
                label="O(m log n) slope",
            )
            if "O(m log n) slope" not in seen_labels:
                seen_labels.add("O(m log n) slope")
                legend_handles.append(h_guide)
                legend_labels.append("O(m log n) slope")

        for backend in backends:
            b_pts = sorted(
                [r for r in t_rows if r["backend"] == backend], key=lambda x: x["edges"]
            )
            if not b_pts:
                continue
            st = BACKEND_STYLE[backend]
            xs = np.array([p["edges"] for p in b_pts], dtype=float)
            med = np.array([p["median_ns"] / 1e6 for p in b_pts], dtype=float)
            q25 = np.array([p["q25_ns"] / 1e6 for p in b_pts], dtype=float)
            q75 = np.array([p["q75_ns"] / 1e6 for p in b_pts], dtype=float)

            (line,) = ax_top.plot(
                xs,
                med,
                color=st["color"],
                marker=st["marker"],
                markersize=5.2,
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                zorder=st["zorder"],
                label=st["label"],
            )
            ax_top.fill_between(xs, q25, q75, color=st["color"], alpha=0.14, linewidth=0)
            if st["label"] not in seen_labels:
                seen_labels.add(st["label"])
                legend_handles.append(line)
                legend_labels.append(st["label"])

            if backend != "pcst_fast_cpp":
                sp = np.array([p["speedup_vs_cpp"] for p in b_pts], dtype=float)
                ax_bot.plot(
                    xs,
                    sp,
                    color=st["color"],
                    marker=st["marker"],
                    markersize=4.8,
                    linestyle=st["linestyle"],
                    linewidth=st["linewidth"],
                    zorder=st["zorder"],
                )

        ax_top.set_xscale("log")
        ax_top.set_yscale("log")
        ax_top.set_title(TOPOLOGY_TITLES.get(topo, topo))
        ax_top.yaxis.set_major_formatter(mticker.FuncFormatter(_format_ms))
        plt.setp(ax_top.get_xticklabels(), visible=False)
        if col == 0:
            ax_top.set_ylabel("Median solve time")

        ax_bot.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=1)
        ax_bot.axhspan(1.0, 4.0, color="#009E73", alpha=0.05, zorder=0)
        ax_bot.set_xscale("log")
        ax_bot.xaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
        ax_bot.set_xlabel("Edges (m)")
        all_sp = [
            p["speedup_vs_cpp"]
            for p in t_rows
            if p["backend"] != "pcst_fast_cpp" and p["speedup_vs_cpp"] is not None
        ]
        ymax = max(1.6, math.ceil((max(all_sp) + 0.18) * 5.0) / 5.0) if all_sp else 2.0
        ymin = min(0.85, math.floor((min(all_sp) - 0.08) * 5.0) / 5.0) if all_sp else 0.8
        ax_bot.set_ylim(ymin, ymax)
        ax_bot.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f×"))
        if col == 0:
            ax_bot.set_ylabel("Speedup vs C++")

    fig.suptitle(
        "Runtime Scalability Across Graph Topologies (Unrooted Strong Pruning)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(legend_labels),
        frameon=True,
    )
    fig.text(
        0.5,
        0.005,
        _provenance_footer(meta),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#475569",
    )
    fig.subplots_adjust(top=0.84, bottom=0.12)
    paths = _save_fig(fig, fig_dir, "fig1_size_scaling")
    plt.close(fig)
    return paths


def _plot_memory_scaling(
    plt: Any, mticker: Any, meta: dict[str, Any], rows: list[dict[str, Any]], fig_dir: Path
) -> list[Path]:
    suite_rows = [r for r in rows if r["suite"] == "size"]
    if not suite_rows:
        return []

    topos = [t for t in ("grid", "ba", "er", "geometric") if any(r["topology"] == t for r in suite_rows)]
    backends = [
        b
        for b in ("pcst_fast_cpp", "steinerx_rust", "steinerx_py_numpy", "pcst_fast_py")
        if any(r["backend"] == b for r in suite_rows)
    ]

    ncols = len(topos)
    fig, axes = plt.subplots(1, ncols, figsize=(3.7 * ncols, 3.8), sharey=True)
    if ncols == 1:
        axes = [axes]

    legend_handles = []
    legend_labels = []
    seen: set[str] = set()

    for col, (ax, topo) in enumerate(zip(axes, topos)):
        t_rows = [r for r in suite_rows if r["topology"] == topo]
        for backend in backends:
            pts = sorted([r for r in t_rows if r["backend"] == backend], key=lambda x: x["edges"])
            if not pts:
                continue
            st = BACKEND_STYLE[backend]
            xs = np.array([p["edges"] for p in pts], dtype=float)
            mb = np.array([p["peak_rss_kb_median"] / 1024.0 for p in pts], dtype=float)
            (line,) = ax.plot(
                xs,
                mb,
                color=st["color"],
                marker=st["marker"],
                markersize=5.2,
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                zorder=st["zorder"],
                label=st["label"],
            )
            if st["label"] not in seen:
                seen.add(st["label"])
                legend_handles.append(line)
                legend_labels.append(st["label"])

        # Annotate largest-point native RSS comparison
        cpp_pts = sorted([r for r in t_rows if r["backend"] == "pcst_fast_cpp"], key=lambda x: x["edges"])
        rs_pts = sorted([r for r in t_rows if r["backend"] == "steinerx_rust"], key=lambda x: x["edges"])
        if cpp_pts and rs_pts:
            c_mb = cpp_pts[-1]["peak_rss_kb_median"] / 1024.0
            r_mb = rs_pts[-1]["peak_rss_kb_median"] / 1024.0
            pct = (1.0 - r_mb / c_mb) * 100.0 if c_mb > 0 else 0.0
            tag = f"Rust: {r_mb:.1f} MB\nC++: {c_mb:.1f} MB\n({pct:+.0f}% saved)" if pct >= 0 else f"Rust: {r_mb:.1f} MB\nC++: {c_mb:.1f} MB"
            ax.text(
                0.05,
                0.93,
                tag,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8,
                color="#1E293B",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(TOPOLOGY_TITLES.get(topo, topo))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g} MB"))
        ax.set_xlabel("Edges (m)")
        if col == 0:
            ax.set_ylabel("Peak RSS (MB)")

    fig.suptitle(
        "Peak Memory Footprint (RSS) Scaling Across Topologies",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(legend_labels),
        frameon=True,
    )
    fig.text(
        0.5,
        -0.02,
        _provenance_footer(meta),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#475569",
    )
    fig.subplots_adjust(top=0.79, bottom=0.16, wspace=0.14)
    paths = _save_fig(fig, fig_dir, "fig2_memory_scaling")
    plt.close(fig)
    return paths


def _plot_density_and_sparsity(
    plt: Any, mticker: Any, meta: dict[str, Any], rows: list[dict[str, Any]], fig_dir: Path
) -> list[Path]:
    d_rows = [r for r in rows if r["suite"] == "density"]
    s_rows = [r for r in rows if r["suite"] == "sparsity"]
    if not d_rows and not s_rows:
        return []

    fig = plt.figure(figsize=(12.2, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.9, 1.05], hspace=0.16, wspace=0.24)

    # Left column: Edge density scaling
    if d_rows:
        ax_dt = fig.add_subplot(gs[0, 0])
        ax_db = fig.add_subplot(gs[1, 0], sharex=ax_dt)
        n_fixed = d_rows[0]["nodes"]
        d_backends = [
            b
            for b in ("pcst_fast_cpp", "pcst_fast_py", "steinerx_rust", "steinerx_py_numpy")
            if any(r["backend"] == b for r in d_rows)
        ]
        for backend in d_backends:
            pts = sorted([r for r in d_rows if r["backend"] == backend], key=lambda x: x["param_value"])
            st = BACKEND_STYLE[backend]
            xs = np.array([p["param_value"] for p in pts], dtype=float)
            med = np.array([p["median_ns"] / 1e6 for p in pts], dtype=float)
            q25 = np.array([p["q25_ns"] / 1e6 for p in pts], dtype=float)
            q75 = np.array([p["q75_ns"] / 1e6 for p in pts], dtype=float)
            ax_dt.plot(
                xs, med, color=st["color"], marker=st["marker"], markersize=5.2,
                linestyle=st["linestyle"], linewidth=st["linewidth"], label=st["label"],
            )
            ax_dt.fill_between(xs, q25, q75, color=st["color"], alpha=0.14, linewidth=0)
            if backend != "pcst_fast_cpp":
                sp = np.array([p["speedup_vs_cpp"] for p in pts], dtype=float)
                ax_db.plot(
                    xs, sp, color=st["color"], marker=st["marker"], markersize=4.8,
                    linestyle=st["linestyle"], linewidth=st["linewidth"], label=st["label"],
                )

        ax_dt.set_xscale("log", base=2)
        ax_dt.set_yscale("log")
        ax_dt.set_title(f"Edge-Density Scaling (Erdős–Rényi, n = {n_fixed:,})")
        ax_dt.set_ylabel("Median solve time")
        ax_dt.yaxis.set_major_formatter(mticker.FuncFormatter(_format_ms))
        ax_dt.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=(2.0, 3.0, 5.0)))
        ax_dt.yaxis.set_minor_formatter(mticker.FuncFormatter(_format_ms))
        plt.setp(ax_dt.get_xticklabels(), visible=False)
        ax_dt.legend(loc="upper left")

        ax_db.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.0)
        ax_db.axhspan(1.0, 4.0, color="#009E73", alpha=0.05)
        ax_db.set_xscale("log", base=2)
        ax_db.set_xticks([3, 6, 12, 24, 48])
        ax_db.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax_db.set_xlabel(r"Average degree ($\bar{d}$)")
        ax_db.set_ylabel("Speedup vs C++")
        sp_vals = [r["speedup_vs_cpp"] for r in d_rows if r["backend"] != "pcst_fast_cpp" and r["speedup_vs_cpp"]]
        if sp_vals:
            ax_db.set_ylim(min(0.85, min(sp_vals) - 0.1), max(1.5, max(sp_vals) + 0.15))
        ax_db.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f×"))

    # Right column: Terminal sparsity scaling (BA + Grid, strong vs gw)
    if s_rows:
        ax_st = fig.add_subplot(gs[0, 1])
        ax_sb = fig.add_subplot(gs[1, 1], sharex=ax_st)
        n_fixed = s_rows[0]["nodes"]

        series_specs = [
            ("ba", "strong", "steinerx_rust", "BA · SteinerX (strong)", "#0072B2", "o", "-"),
            ("ba", "strong", "pcst_fast_cpp", "BA · pcst_fast (strong)", "#334155", "s", "--"),
            ("grid", "strong", "steinerx_rust", "Grid · SteinerX (strong)", "#009E73", "^", "-"),
            ("grid", "strong", "pcst_fast_cpp", "Grid · pcst_fast (strong)", "#94A3B8", "D", "--"),
        ]
        for topo, prun, backend, label, color, marker, ls in series_specs:
            pts = sorted(
                [r for r in s_rows if r["topology"] == topo and r["pruning"] == prun and r["backend"] == backend],
                key=lambda x: x["param_value"],
            )
            if not pts:
                continue
            xs = np.array([p["param_value"] for p in pts], dtype=float)
            med = np.array([p["median_ns"] / 1e6 for p in pts], dtype=float)
            q25 = np.array([p["q25_ns"] / 1e6 for p in pts], dtype=float)
            q75 = np.array([p["q75_ns"] / 1e6 for p in pts], dtype=float)
            ax_st.plot(xs, med, color=color, marker=marker, markersize=5.0, linestyle=ls, linewidth=2.0, label=label)
            ax_st.fill_between(xs, q25, q75, color=color, alpha=0.12, linewidth=0)

        # Bottom speedup panel shows both strong and gw for BA and Grid
        sp_specs = [
            ("ba", "strong", "BA (strong)", "#0072B2", "o", "-"),
            ("ba", "gw", "BA (gw)", "#56B4E9", "o", ":"),
            ("grid", "strong", "Grid (strong)", "#009E73", "^", "-"),
            ("grid", "gw", "Grid (gw)", "#E69F00", "^", ":"),
        ]
        all_sp = []
        for topo, prun, label, color, marker, ls in sp_specs:
            pts = sorted(
                [r for r in s_rows if r["topology"] == topo and r["pruning"] == prun and r["backend"] == "steinerx_rust"],
                key=lambda x: x["param_value"],
            )
            if not pts:
                continue
            xs = np.array([p["param_value"] for p in pts], dtype=float)
            sp = np.array([p["speedup_vs_cpp"] for p in pts], dtype=float)
            all_sp.extend(sp.tolist())
            ax_sb.plot(xs, sp, color=color, marker=marker, markersize=4.8, linestyle=ls, linewidth=1.9, label=label)

        ax_st.set_xscale("log")
        ax_st.set_title(f"Terminal Sparsity: GraphRAG → Dense (n = {n_fixed:,})")
        ax_st.set_ylabel("Median solve time")
        ax_st.yaxis.set_major_formatter(mticker.FuncFormatter(_format_ms))
        plt.setp(ax_st.get_xticklabels(), visible=False)
        ax_st.legend(loc="best", fontsize=8)

        ax_sb.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.0)
        ax_sb.axhspan(1.0, 4.0, color="#009E73", alpha=0.05)
        ax_sb.set_xscale("log")
        ax_sb.xaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
        ax_sb.set_xlabel("Nonzero prize terminals (k)")
        ax_sb.set_ylabel("Rust speedup vs C++")
        if all_sp:
            ax_sb.set_ylim(min(0.85, min(all_sp) - 0.1), max(1.5, max(all_sp) + 0.18))
        ax_sb.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f×"))
        ax_sb.legend(loc="best", ncol=2, fontsize=8)

    fig.suptitle(
        "Sensitivity to Graph Density and Terminal Sparsity",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.005,
        _provenance_footer(meta),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#475569",
    )
    fig.subplots_adjust(top=0.89, bottom=0.12)
    paths = _save_fig(fig, fig_dir, "fig3_density_and_sparsity")
    plt.close(fig)
    return paths


def _plot_repeated_queries(
    plt: Any, mticker: Any, meta: dict[str, Any], rows: list[dict[str, Any]], fig_dir: Path
) -> list[Path]:
    r_rows = [r for r in rows if r["suite"] == "repeated"]
    if not r_rows:
        return []

    topos = [t for t in ("ba", "grid") if any(r["topology"] == t for r in r_rows)]
    backends = [
        b
        for b in (
            "pcst_fast_cpp",
            "pcst_fast_py",
            "steinerx_rust",
            "steinerx_py_numpy",
            "steinerx_py_labeled",
        )
        if any(r["backend"] == b for r in r_rows)
    ]

    ncols = len(topos)
    fig = plt.figure(figsize=(5.9 * ncols, 6.0))
    gs = fig.add_gridspec(2, ncols, height_ratios=[1.85, 1.1], hspace=0.22, wspace=0.22)

    legend_handles = []
    legend_labels = []
    seen: set[str] = set()

    for col, topo in enumerate(topos):
        ax_top = fig.add_subplot(gs[0, col])
        ax_bot = fig.add_subplot(gs[1, col], sharex=ax_top)
        t_rows = [r for r in r_rows if r["topology"] == topo]
        n_fixed = t_rows[0]["nodes"]

        for backend in backends:
            pts = sorted([r for r in t_rows if r["backend"] == backend], key=lambda x: x["param_value"])
            if not pts:
                continue
            st = BACKEND_STYLE[backend]
            xs = np.array([p["param_value"] for p in pts], dtype=float)
            cum = np.array([p["cumulative_median_ns"] / 1e6 for p in pts], dtype=float)
            q25 = np.array([p["cumulative_q25_ns"] / 1e6 for p in pts], dtype=float)
            q75 = np.array([p["cumulative_q75_ns"] / 1e6 for p in pts], dtype=float)

            (line,) = ax_top.plot(
                xs, cum, color=st["color"], marker=st["marker"], markersize=5.2,
                linestyle=st["linestyle"], linewidth=st["linewidth"], zorder=st["zorder"],
                label=st["label"],
            )
            ax_top.fill_between(xs, q25, q75, color=st["color"], alpha=0.13, linewidth=0)
            if st["label"] not in seen:
                seen.add(st["label"])
                legend_handles.append(line)
                legend_labels.append(st["label"])

            if backend != "pcst_fast_cpp":
                sp = np.array([p["cumulative_speedup_vs_cpp"] for p in pts], dtype=float)
                ax_bot.plot(
                    xs, sp, color=st["color"], marker=st["marker"], markersize=4.8,
                    linestyle=st["linestyle"], linewidth=st["linewidth"], zorder=st["zorder"],
                )

        ax_top.set_xscale("log", base=2)
        ax_top.set_yscale("log")
        ax_top.set_title(f"{TOPOLOGY_TITLES.get(topo, topo)} (n = {n_fixed:,}, 20 sparse terminals)")
        ax_top.yaxis.set_major_formatter(mticker.FuncFormatter(_format_ms))
        plt.setp(ax_top.get_xticklabels(), visible=False)
        if col == 0:
            ax_top.set_ylabel("Cumulative time\n(prep + Q solves)")

        q_ticks = sorted({int(p["param_value"]) for p in t_rows})
        ax_bot.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.0)
        ax_bot.axhspan(1.0, 4.0, color="#009E73", alpha=0.05)
        ax_bot.set_xscale("log", base=2)
        ax_bot.set_xticks(q_ticks)
        ax_bot.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax_bot.set_xlabel("Number of prize queries on shared graph (Q)")
        all_sp = [
            p["cumulative_speedup_vs_cpp"]
            for p in t_rows
            if p["backend"] != "pcst_fast_cpp" and p["cumulative_speedup_vs_cpp"] is not None
        ]
        if all_sp:
            ax_bot.set_ylim(max(0.0, min(0.6, min(all_sp) - 0.1)), max(1.6, max(all_sp) + 0.18))
        ax_bot.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f×"))
        if col == 0:
            ax_bot.set_ylabel("Speedup vs C++")

    fig.suptitle(
        "Repeated-Query Amortization: Shared Graph Reuse (Native & Python API) vs pcst_fast",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(legend_labels),
        frameon=True,
    )
    fig.text(
        0.5,
        0.005,
        _provenance_footer(meta),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#475569",
    )
    fig.subplots_adjust(top=0.84, bottom=0.12)
    paths = _save_fig(fig, fig_dir, "fig4_repeated_queries")
    plt.close(fig)
    return paths


def _plot_modes_summary(
    plt: Any, mticker: Any, meta: dict[str, Any], rows: list[dict[str, Any]], fig_dir: Path
) -> list[Path]:
    m_rows = [r for r in rows if r["suite"] == "modes"]
    if not m_rows:
        return []

    topos = [t for t in ("grid", "ba") if any(r["topology"] == t for r in m_rows)]
    modes = [m for m in ("unrooted", "rooted", "forest_4", "forest_16") if any(r["param_value"] == m for r in m_rows)]

    bar_series = [
        ("steinerx_rust", "strong", "SteinerX Rust (strong)", "#0072B2"),
        ("steinerx_rust", "gw", "SteinerX Rust (gw)", "#56B4E9"),
        ("steinerx_py_numpy", "strong", "SteinerX Python NumPy (strong)", "#009E73"),
    ]
    active_series = [
        spec
        for spec in bar_series
        if any(r["backend"] == spec[0] and r["pruning"] == spec[1] for r in m_rows)
    ]

    ncols = len(topos)
    fig, axes = plt.subplots(1, ncols, figsize=(5.8 * ncols, 4.4), sharey=True)
    if ncols == 1:
        axes = [axes]

    y = np.arange(len(modes))
    n_bars = len(active_series)
    bar_h = 0.72 / max(n_bars, 1)

    max_val = 1.5
    for col, (ax, topo) in enumerate(zip(axes, topos)):
        t_rows = [r for r in m_rows if r["topology"] == topo]
        n_fixed = t_rows[0]["nodes"]
        ax.axvline(1.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
        for s_idx, (backend, pruning, label, color) in enumerate(active_series):
            offset = (s_idx - (n_bars - 1) / 2.0) * bar_h
            vals = []
            for mode in modes:
                match = [
                    r for r in t_rows
                    if r["param_value"] == mode and r["backend"] == backend and r["pruning"] == pruning
                ]
                vals.append(match[0]["speedup_vs_cpp"] if match and match[0]["speedup_vs_cpp"] else 0.0)
            max_val = max(max_val, max(vals, default=1.0))
            bars = ax.barh(
                y + offset,
                vals,
                height=bar_h * 0.9,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                label=label if col == 0 else None,
                zorder=3,
            )
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(
                        v + 0.03,
                        bar.get_y() + bar.get_height() / 2.0,
                        f"{v:.2f}×",
                        va="center",
                        ha="left",
                        fontsize=8.5,
                        color="#1E293B",
                        fontweight="normal",
                    )

        ax.set_yticks(y)
        ax.set_yticklabels([MODE_LABELS.get(m, m) for m in modes])
        ax.set_title(f"{TOPOLOGY_TITLES.get(topo, topo)} (n = {n_fixed:,})")
        ax.set_xlabel("Speedup vs native C++ pcst_fast (higher is better)")
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f×"))

    axes[0].invert_yaxis()
    for ax in axes:
        ax.set_xlim(0.0, max_val * 1.18)

    fig.suptitle(
        "Speedup Across Problem Constraints and Pruning Modes",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(labels),
        frameon=True,
    )
    fig.text(
        0.5,
        -0.02,
        _provenance_footer(meta),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#475569",
    )
    fig.subplots_adjust(top=0.80, bottom=0.16, wspace=0.14)
    paths = _save_fig(fig, fig_dir, "fig5_modes_summary")
    plt.close(fig)
    return paths


def render_all(results_dir: Path, figures_dir: Path | None = None) -> list[Path]:
    plt, mticker = _import_matplotlib()
    _configure_style(plt)
    meta, summary = _load_run(results_dir)
    out_dir = figures_dir or (results_dir / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    for plot_fn in (
        _plot_size_scaling,
        _plot_memory_scaling,
        _plot_density_and_sparsity,
        _plot_repeated_queries,
        _plot_modes_summary,
    ):
        generated.extend(plot_fn(plt, mticker, meta, summary, out_dir))

    print(f"Rendered {len(generated) // 2} figures ({len(generated)} files) to {out_dir}:")
    for p in generated:
        if p.suffix == ".png":
            print(f"  - {p}")
    return generated


def _find_latest_results_dir() -> Path:
    root = PROJECT_DIR / "benchmarks" / "results"
    if not root.exists():
        raise SystemExit(f"No results directory found at {root}")
    candidates = sorted(
        [d for d in root.iterdir() if d.is_dir() and (d / "summary.json").exists()],
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        raise SystemExit(f"No completed scalability runs found under {root}")
    return candidates[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results_dir",
        type=Path,
        nargs="?",
        default=None,
        help="Path to a run_scalability.py output directory (defaults to latest run)",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Explicitly render from the most recent run in benchmarks/results/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override directory for generated figures",
    )
    args = parser.parse_args()

    target = args.results_dir if (args.results_dir is not None and not args.latest) else _find_latest_results_dir()
    render_all(target, args.output_dir)


if __name__ == "__main__":
    main()
