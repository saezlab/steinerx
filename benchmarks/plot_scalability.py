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

    s_topos = [t for t in ("ba", "grid") if any(r["topology"] == t for r in s_rows)]
    ncols = (1 if d_rows else 0) + len(s_topos)
    fig = plt.figure(figsize=(4.9 * ncols, 5.9))
    gs = fig.add_gridspec(2, ncols, height_ratios=[1.85, 1.1], hspace=0.18, wspace=0.22)

    col_idx = 0
    # Column 0: Edge density scaling
    if d_rows:
        ax_dt = fig.add_subplot(gs[0, col_idx])
        ax_db = fig.add_subplot(gs[1, col_idx], sharex=ax_dt)
        col_idx += 1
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
                xs, med, color=st["color"], marker=st["marker"], markersize=5.0,
                linestyle=st["linestyle"], linewidth=st["linewidth"], label=st["label"],
            )
            ax_dt.fill_between(xs, q25, q75, color=st["color"], alpha=0.14, linewidth=0)
            if backend != "pcst_fast_cpp":
                sp = np.array([p["speedup_vs_cpp"] for p in pts], dtype=float)
                ax_db.plot(
                    xs, sp, color=st["color"], marker=st["marker"], markersize=4.6,
                    linestyle=st["linestyle"], linewidth=st["linewidth"], label=st["label"],
                )

        ax_dt.set_xscale("log", base=2)
        ax_dt.set_yscale("log")
        ax_dt.set_title(f"Edge Density (Erdős–Rényi, n = {n_fixed:,})")
        ax_dt.set_ylabel("Median solve time")
        ax_dt.yaxis.set_major_formatter(mticker.FuncFormatter(_format_ms))
        ax_dt.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=(2.0, 3.0, 5.0)))
        ax_dt.yaxis.set_minor_formatter(mticker.FuncFormatter(_format_ms))
        plt.setp(ax_dt.get_xticklabels(), visible=False)
        ax_dt.legend(loc="upper left", fontsize=8)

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

    # Sparsity columns: one per topology showing Rust & Python NumPy across strong and gw
    time_specs = [
        ("pcst_fast_cpp", "strong", "pcst_fast C++ (strong)", "#334155", "s", "--"),
        ("steinerx_rust", "strong", "SteinerX Rust (strong)", "#0072B2", "o", "-"),
        ("steinerx_rust", "gw", "SteinerX Rust (gw)", "#56B4E9", "o", ":"),
        ("steinerx_py_numpy", "strong", "SteinerX Py NumPy (strong)", "#009E73", "^", "-."),
        ("steinerx_py_numpy", "gw", "SteinerX Py NumPy (gw)", "#E69F00", "v", (0, (4, 2))),
    ]
    for topo in s_topos:
        ax_st = fig.add_subplot(gs[0, col_idx])
        ax_sb = fig.add_subplot(gs[1, col_idx], sharex=ax_st)
        t_rows = [r for r in s_rows if r["topology"] == topo]
        n_fixed = t_rows[0]["nodes"]

        all_sp = []
        for backend, prun, label, color, marker, ls in time_specs:
            pts = sorted(
                [r for r in t_rows if r["backend"] == backend and r["pruning"] == prun],
                key=lambda x: x["param_value"],
            )
            if not pts:
                continue
            xs = np.array([p["param_value"] for p in pts], dtype=float)
            med = np.array([p["median_ns"] / 1e6 for p in pts], dtype=float)
            q25 = np.array([p["q25_ns"] / 1e6 for p in pts], dtype=float)
            q75 = np.array([p["q75_ns"] / 1e6 for p in pts], dtype=float)
            ax_st.plot(
                xs, med, color=color, marker=marker, markersize=4.6,
                linestyle=ls, linewidth=1.9, label=label,
            )
            ax_st.fill_between(xs, q25, q75, color=color, alpha=0.10, linewidth=0)
            if backend != "pcst_fast_cpp":
                sp = np.array([p["speedup_vs_cpp"] for p in pts], dtype=float)
                all_sp.extend(sp.tolist())
                ax_sb.plot(
                    xs, sp, color=color, marker=marker, markersize=4.4,
                    linestyle=ls, linewidth=1.8, label=label.replace("SteinerX ", ""),
                )

        ax_st.set_xscale("log")
        ax_st.set_title(f"Sparsity: {TOPOLOGY_TITLES.get(topo, topo)} (n = {n_fixed:,})")
        ax_st.yaxis.set_major_formatter(mticker.FuncFormatter(_format_ms))
        plt.setp(ax_st.get_xticklabels(), visible=False)
        if col_idx == 0:
            ax_st.set_ylabel("Median solve time")
        ax_st.legend(loc="upper left", fontsize=7.5)

        ax_sb.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.0)
        ax_sb.axhspan(1.0, 4.0, color="#009E73", alpha=0.05)
        ax_sb.set_xscale("log")
        ax_sb.xaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
        ax_sb.set_xlabel("Nonzero prize terminals (k)")
        if col_idx == 0:
            ax_sb.set_ylabel("Speedup vs C++")
        if all_sp:
            ax_sb.set_ylim(min(0.85, min(all_sp) - 0.1), max(1.5, max(all_sp) + 0.22))
        ax_sb.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f×"))
        ax_sb.legend(loc="upper right", ncol=2, fontsize=7.2)
        col_idx += 1

    fig.suptitle(
        "Sensitivity to Graph Density and Terminal Sparsity (Strong & GW Pruning)",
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
        ("steinerx_py_numpy", "gw", "SteinerX Python NumPy (gw)", "#E69F00"),
    ]
    active_series = [
        spec
        for spec in bar_series
        if any(r["backend"] == spec[0] and r["pruning"] == spec[1] for r in m_rows)
    ]

    ncols = len(topos)
    fig, axes = plt.subplots(1, ncols, figsize=(5.8 * ncols, 5.1), sharey=True)
    if ncols == 1:
        axes = [axes]

    y = np.arange(len(modes))
    n_bars = len(active_series)
    bar_h = 0.78 / max(n_bars, 1)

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
        bbox_to_anchor=(0.5, 0.955),
        ncol=2 if len(labels) > 3 else len(labels),
        frameon=True,
    )
    fig.text(
        0.5,
        -0.015,
        _provenance_footer(meta),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#475569",
    )
    fig.subplots_adjust(top=0.78, bottom=0.14, wspace=0.14)
    paths = _save_fig(fig, fig_dir, "fig5_modes_summary")
    plt.close(fig)
    return paths


def _plot_overview(
    plt: Any, mticker: Any, meta: dict[str, Any], rows: list[dict[str, Any]], fig_dir: Path
) -> list[Path]:
    """Render a compact 2x2 hero overview figure suitable for READMEs."""
    size_rows = [r for r in rows if r["suite"] == "size"]
    rep_rows = [r for r in rows if r["suite"] == "repeated"]
    mode_rows = [r for r in rows if r["suite"] == "modes"]
    if not size_rows or not rep_rows or not mode_rows:
        return []

    sparse_rows = [r for r in rows if r["suite"] == "sparsity"]
    dense_rows = [r for r in rows if r["suite"] == "density"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.1))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # (a) Runtime speedup across topologies vs edges m (SteinerX Rust vs C++ pcst_fast)
    topo_styles = [
        ("grid", "2D Grid", "#0072B2", "o", "-"),
        ("geometric", "2D Geometric k-NN", "#009E73", "^", "-."),
        ("ba", "Barabási–Albert (hubs)", "#E69F00", "s", "--"),
        ("er", r"Erdős–Rényi ($\bar{d}=6$)", "#CC79A7", "D", ":"),
    ]
    all_a_sp: list[float] = []
    for topo, label, color, marker, ls in topo_styles:
        pts = sorted(
            [r for r in size_rows if r["topology"] == topo and r["backend"] == "steinerx_rust"],
            key=lambda x: x["edges"],
        )
        if not pts:
            continue
        xs = np.array([p["edges"] for p in pts], dtype=float)
        sp = np.array([p["speedup_vs_cpp"] for p in pts], dtype=float)
        all_a_sp.extend(sp.tolist())
        ax_a.plot(xs, sp, color=color, marker=marker, markersize=5.4, linestyle=ls, linewidth=2.1, label=label)

    ax_a.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax_a.axhspan(1.0, 4.0, color="#009E73", alpha=0.05, zorder=0)
    ax_a.set_xscale("log")
    ax_a.xaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
    ax_a.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f×"))
    if all_a_sp:
        ax_a.set_ylim(0.85, max(2.4, max(all_a_sp) + 0.55))
    ax_a.set_xlabel("Graph edges (m)")
    ax_a.set_ylabel("Speedup vs native C++ pcst_fast")
    ax_a.set_title("(a) Runtime Speedup Across Topologies (Strong Pruning)")
    ax_a.legend(loc="upper right", fontsize=8.5, ncol=2)

    # (b) Peak RSS at largest graph size across all 4 topologies
    topos_b = [t for t in ("grid", "ba", "er", "geometric") if any(r["topology"] == t for r in size_rows)]
    short_names = {"grid": "2D Grid", "ba": "BA Hubs", "er": "Erdős–Rényi", "geometric": "Geometric"}
    max_n = max(r["nodes"] for r in size_rows)
    cpp_mb = []
    rs_mb = []
    for topo in topos_b:
        c_pts = sorted([r for r in size_rows if r["topology"] == topo and r["backend"] == "pcst_fast_cpp"], key=lambda x: x["nodes"])
        r_pts = sorted([r for r in size_rows if r["topology"] == topo and r["backend"] == "steinerx_rust"], key=lambda x: x["nodes"])
        cpp_mb.append(c_pts[-1]["peak_rss_kb_median"] / 1024.0 if c_pts else 0.0)
        rs_mb.append(r_pts[-1]["peak_rss_kb_median"] / 1024.0 if r_pts else 0.0)

    xb = np.arange(len(topos_b))
    w = 0.36
    bars_c = ax_b.bar(xb - w / 2, cpp_mb, width=w, color="#475569", edgecolor="white", label="pcst_fast (C++)", zorder=3)
    bars_r = ax_b.bar(xb + w / 2, rs_mb, width=w, color="#0072B2", edgecolor="white", label="SteinerX (Rust)", zorder=3)
    for bc, br, cm, rm in zip(bars_c, bars_r, cpp_mb, rs_mb):
        ax_b.text(bc.get_x() + bc.get_width() / 2, cm + 1.4, f"{cm:.0f}", ha="center", va="bottom", fontsize=8.2, color="#334155")
        ax_b.text(br.get_x() + br.get_width() / 2, rm + 1.4, f"{rm:.0f}", ha="center", va="bottom", fontsize=8.2, color="#005A8D", fontweight="bold")
        if cm > 0:
            saved = (1.0 - rm / cm) * 100.0
            ax_b.text(
                (bc.get_x() + br.get_x() + br.get_width()) / 2,
                max(cm, rm) + 7.5,
                f"−{saved:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#047857",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ECFDF5", "edgecolor": "#A7F3D0"},
            )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([short_names[t] for t in topos_b])
    ax_b.set_ylabel("Peak RSS (MB, lower is better)")
    ax_b.set_ylim(0, max(cpp_mb + rs_mb, default=50.0) * 1.24)
    ax_b.set_title(f"(b) Peak Memory Footprint at n = {max_n:,}")
    ax_b.legend(loc="upper left", fontsize=8.5)

    # (c) Repeated-query amortization on BA hubs (prep + Q solves vs C++ pcst_fast)
    ba_rep = [r for r in rep_rows if r["topology"] == "ba"]
    if not ba_rep:
        ba_rep = rep_rows
    n_rep = ba_rep[0]["nodes"]
    rep_backends = [
        b
        for b in ("steinerx_rust", "steinerx_py_numpy", "steinerx_py_labeled")
        if any(r["backend"] == b for r in ba_rep)
    ]
    all_c_sp: list[float] = []
    for backend in rep_backends:
        pts = sorted([r for r in ba_rep if r["backend"] == backend], key=lambda x: x["param_value"])
        st = BACKEND_STYLE[backend]
        xs = np.array([p["param_value"] for p in pts], dtype=float)
        sp = np.array([p["cumulative_speedup_vs_cpp"] for p in pts], dtype=float)
        all_c_sp.extend(sp.tolist())
        ax_c.plot(
            xs, sp, color=st["color"], marker=st["marker"], markersize=5.4,
            linestyle=st["linestyle"], linewidth=st["linewidth"], label=st["label"],
        )

    q_ticks = sorted({int(p["param_value"]) for p in ba_rep})
    ax_c.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax_c.axhspan(1.0, 4.0, color="#009E73", alpha=0.05, zorder=0)
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks(q_ticks)
    ax_c.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_c.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f×"))
    if all_c_sp:
        ax_c.set_ylim(min(0.85, min(all_c_sp) - 0.12), max(1.65, max(all_c_sp) + 0.16))
    ax_c.set_xlabel("Queries on shared graph (Q, incl. one-time prep)")
    ax_c.set_ylabel("Cumulative speedup vs C++")
    ax_c.set_title(f"(c) Shared-Graph Reuse: Native & Python (BA, n = {n_rep:,})")
    ax_c.legend(loc="lower right", fontsize=8.5)

    # (d) Representative regimes across Rust & Python NumPy (strong pruning)
    regime_defs = [
        ("Sparse GraphRAG\n(BA, k = 5)", sparse_rows, lambda r: r["topology"] == "ba" and r["param_value"] == 5 and r["pruning"] == "strong"),
        ("Rooted tree\n(BA hubs)", mode_rows, lambda r: r["topology"] == "ba" and r["param_value"] == "rooted" and r["pruning"] == "strong"),
        ("Dense graph\n" + r"(ER, $\bar{d}=48$)", dense_rows, lambda r: r["param_value"] == 48.0),
        ("16-tree forest\n(2D Grid)", mode_rows, lambda r: r["topology"] == "grid" and r["param_value"] == "forest_16" and r["pruning"] == "strong"),
        ("Unrooted tree\n(2D Grid)", mode_rows, lambda r: r["topology"] == "grid" and r["param_value"] == "unrooted" and r["pruning"] == "strong"),
    ]
    labels_d = []
    rs_vals = []
    py_vals = []
    for label, pool, pred in regime_defs:
        rs_match = [r for r in pool if pred(r) and r["backend"] == "steinerx_rust"]
        py_match = [r for r in pool if pred(r) and r["backend"] == "steinerx_py_numpy"]
        if not rs_match:
            continue
        labels_d.append(label)
        rs_vals.append(rs_match[0]["speedup_vs_cpp"] or 0.0)
        py_vals.append(py_match[0]["speedup_vs_cpp"] if py_match and py_match[0]["speedup_vs_cpp"] else 0.0)

    yd = np.arange(len(labels_d))
    bh = 0.35
    ax_d.axvline(1.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    bars_dr = ax_d.barh(yd - bh / 2, rs_vals, height=bh * 0.92, color="#0072B2", edgecolor="white", label="SteinerX (Rust)", zorder=3)
    if any(v > 0 for v in py_vals):
        bars_dp = ax_d.barh(yd + bh / 2, py_vals, height=bh * 0.92, color="#009E73", edgecolor="white", label="SteinerX (Python NumPy)", zorder=3)
        for bar, v in zip(bars_dp, py_vals):
            if v > 0:
                ax_d.text(v + 0.03, bar.get_y() + bar.get_height() / 2, f"{v:.2f}×", va="center", ha="left", fontsize=8.3, color="#065F46")
    for bar, v in zip(bars_dr, rs_vals):
        if v > 0:
            ax_d.text(v + 0.03, bar.get_y() + bar.get_height() / 2, f"{v:.2f}×", va="center", ha="left", fontsize=8.3, color="#005A8D", fontweight="bold")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(labels_d, fontsize=8.8)
    ax_d.set_ylim(len(labels_d) - 0.45, -1.2)
    ax_d.set_xlim(0.0, max(rs_vals + py_vals, default=1.5) * 1.19)
    ax_d.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f×"))
    ax_d.set_xlabel("Speedup vs native C++ pcst_fast (higher is better)")
    ax_d.set_title("(d) Representative Workloads (Native Rust & Python API)")
    ax_d.legend(loc="upper center", ncol=2, fontsize=8.5)

    fig.suptitle(
        "SteinerX vs. C++ pcst_fast: Scalability, Memory, and Python API Performance",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.008,
        _provenance_footer(meta),
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#475569",
    )
    fig.subplots_adjust(top=0.905, bottom=0.09, left=0.075, right=0.98, wspace=0.31, hspace=0.35)
    paths = _save_fig(fig, fig_dir, "fig0_overview")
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
        _plot_overview,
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
