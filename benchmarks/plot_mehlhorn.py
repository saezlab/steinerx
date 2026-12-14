"""Render the 3-panel mandatory-terminal Steiner tree benchmark figure.

Runs ``benchmarks/bench_mehlhorn.py --json`` and
``cargo bench --bench localized_mehlhorn --features bench-internals -- --bench --json``
(or loads saved JSON files via ``--nx-json`` / ``--local-json``) and renders a
publication-grade figure matching ``assets/benchmark_overview.png``.

Usage:
    pixi run -e bench plot-mehlhorn
    python benchmarks/plot_mehlhorn.py --output assets/benchmark_mehlhorn.png
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure headless rendering and writable matplotlib cache before import.
os.environ.setdefault("MPLBACKEND", "Agg")
if "MPLCONFIGDIR" not in os.environ:
    default_mpl = Path.home() / ".matplotlib"
    if not (default_mpl.exists() and os.access(default_mpl, os.W_OK)):
        mpl_tmp = Path(tempfile.gettempdir()) / f"steinerx-mpl-{os.getuid()}"
        mpl_tmp.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_tmp)

import networkx as nx
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _import_matplotlib():
    try:
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required to render plots.\n"
            "Run via `pixi run -e bench plot-mehlhorn` or install `.[bench]`."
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
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "legend.framealpha": 0.94,
    })


def _parse_ndjson(text: str) -> list[dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            rows.append(json.loads(line))
    return rows


def _run_nx_bench() -> list[dict[str, Any]]:
    proc = subprocess.run(
        [sys.executable, str(PROJECT_DIR / "benchmarks" / "bench_mehlhorn.py"), "--json"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    rows = _parse_ndjson(proc.stdout)
    if not rows:
        raise RuntimeError(f"bench_mehlhorn.py produced no JSON rows:\n{proc.stderr}")
    return rows


def _run_local_bench() -> list[dict[str, Any]]:
    proc = subprocess.run(
        [
            "cargo",
            "bench",
            "--bench",
            "localized_mehlhorn",
            "--features",
            "bench-internals",
            "--",
            "--bench",
            "--json",
        ],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    rows = _parse_ndjson(proc.stdout)
    if not rows:
        raise RuntimeError(f"localized_mehlhorn produced no JSON rows:\n{proc.stderr}")
    return rows


def _detect_metadata(nx_rows: list[dict[str, Any]]) -> str:
    rustc_ver = "rustc"
    try:
        out = subprocess.run(
            ["rustc", "-V"], capture_output=True, text=True, check=True
        ).stdout.strip()
        rustc_ver = " ".join(out.split()[:2])
    except Exception:
        pass

    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if brand:
                cpu = brand
        except Exception:
            pass

    max_diff = max(r["max_cost_diff"] for r in nx_rows)
    py_ver = f"Python {sys.version_info.major}.{sys.version_info.minor}"
    return (
        f"{cpu}  ·  {rustc_ver} (--release)  ·  {py_ver} / NetworkX {nx.__version__}  ·  "
        f"Exact cost parity (max rel. diff {max_diff:.1e})"
    )


def _fmt_ms(ms: float) -> str:
    if ms >= 10.0:
        return f"{ms:.1f}"
    if ms >= 1.0:
        return f"{ms:.2f}"
    if ms >= 0.1:
        return f"{ms:.2f}"
    return f"{ms:.3f}"


def _fmt_k(n: int) -> str:
    if n >= 1000:
        return f"{n // 1000}k"
    return str(n)


def render_figure(
    nx_rows: list[dict[str, Any]],
    local_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    plt, mticker = _import_matplotlib()
    _configure_style(plt)

    local_by_name = {r["workload"]: r for r in local_rows}

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1,
        3,
        figsize=(16.8, 5.2),
        gridspec_kw={"width_ratios": [1.05, 1.0, 1.25], "wspace": 0.44},
    )

    # ------------------------------------------------------------------
    # Panel (a): Performance vs NetworkX (grouped bars, log latency)
    # ------------------------------------------------------------------
    label_map = {
        "er_2k_k10": "ER 2k\n(k = 10)",
        "er_16k_k20": "ER 16k\n(k = 20)",
        "ba_16k_k20": "BA 16k\n(k = 20)",
    }
    x = np.arange(len(nx_rows))
    width = 0.25

    nx_ms = [r["nx_median_ms"] for r in nx_rows]
    sx1_ms = [r["sx_median_ms"] for r in nx_rows]
    sx4_ms = [r["batch_4w_per_query_ms"] for r in nx_rows]

    bars_nx = ax_a.bar(
        x - width, nx_ms, width, label="NetworkX (mehlhorn)", color="#475569", zorder=3
    )
    bars_sx1 = ax_a.bar(
        x, sx1_ms, width, label="SteinerX Solver (1w)", color="#0072B2", zorder=3
    )
    bars_sx4 = ax_a.bar(
        x + width,
        sx4_ms,
        width,
        label="SteinerX BatchSolver (4w / q)",
        color="#009E73",
        zorder=3,
    )

    ax_a.set_yscale("log")
    ax_a.set_ylim(0.008, 3500.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([label_map.get(r["workload"], r["workload"]) for r in nx_rows])
    ax_a.set_ylabel("Latency per query (ms, lower is better)")
    ax_a.set_title("(a) Performance vs NetworkX", pad=10)
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))

    for bar, val in zip(bars_nx, nx_ms):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.18,
            _fmt_ms(val),
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#334155",
        )
    for bar, val in zip(bars_sx1, sx1_ms):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.18,
            _fmt_ms(val),
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#005282",
            fontweight="bold",
        )
    for bar, val in zip(bars_sx4, sx4_ms):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.18,
            _fmt_ms(val),
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#047857",
        )

    for idx, r in enumerate(nx_rows):
        top_y = r["nx_median_ms"] * 2.45
        ax_a.text(
            x[idx],
            top_y,
            f"{r['speedup_1w']:.0f}× (1w)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#047857",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "#ECFDF5",
                "edgecolor": "#86EFAC",
                "linewidth": 0.8,
            },
        )

    ax_a.legend(loc="upper center", ncol=1, fontsize=7.9, bbox_to_anchor=(0.5, 0.99))

    # ------------------------------------------------------------------
    # Panel (b): Localized Query Scaling on 2D Grids (log-log)
    # ------------------------------------------------------------------
    sizes = [1024, 16384, 102400]
    prefixes = ["grid_1k", "grid_16k", "grid_102k"]

    series = [
        ("k2_local", "k = 2 local (exact bidir.)", "#009E73", "^", "-"),
        ("k5_local", "k = 5 local (3×3 box)", "#0072B2", "o", "-"),
        ("k10_local", "k = 10 local (5×5 box)", "#E69F00", "s", "-."),
        ("k5_spread", "k = 5 spread (corners)", "#475569", "D", "--"),
    ]

    for suffix, label, color, marker, ls in series:
        ys = [local_by_name[f"{p}_{suffix}"]["reused_median_us"] for p in prefixes]
        ax_b.plot(
            sizes,
            ys,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.1,
            markersize=6.0,
            zorder=4,
        )

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xticks(sizes)
    ax_b.set_xticklabels(["1k", "16k", "102k"])
    ax_b.xaxis.set_minor_locator(mticker.NullLocator())
    ax_b.set_xlim(700, 175_000)
    ax_b.set_ylim(0.08, 60_000)
    ax_b.yaxis.set_major_formatter(
        mticker.FuncFormatter(
            lambda v, _: (
                f"{int(v // 1000)} ms"
                if v >= 1000
                else (f"{v:g} µs")
            )
        )
    )
    ax_b.set_xlabel("Graph size (vertices)")
    ax_b.set_ylabel("Median latency (reused Solver)")
    ax_b.set_title("(b) Localized Query Scaling (2D Grid)", pad=10)

    # Highlight the flat localized band in the open mid-band above the local curves.
    k5_102k = local_by_name["grid_102k_k5_local"]["reused_median_us"]
    spread_102k = local_by_name["grid_102k_k5_spread"]["reused_median_us"]
    ax_b.annotate(
        f"k=5 local @ 102k:\n{k5_102k:.2f} µs (8 nodes)",
        xy=(102400, k5_102k * 1.15),
        xytext=(5500, 14.0),
        fontsize=8.0,
        fontweight="bold",
        color="#005282",
        arrowprops={
            "arrowstyle": "->",
            "color": "#0072B2",
            "lw": 1.1,
            "connectionstyle": "arc3,rad=-0.15",
        },
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#EFF6FF",
            "edgecolor": "#93C5FD",
            "linewidth": 0.85,
        },
    )
    ax_b.annotate(
        f"{spread_102k / 1000:.1f} ms",
        xy=(102400, spread_102k),
        xytext=(52000, spread_102k * 2.0),
        fontsize=8.0,
        fontweight="bold",
        color="#334155",
    )
    ax_b.legend(loc="upper left", fontsize=7.9)

    # ------------------------------------------------------------------
    # Panel (c): Graph Exploration (% of vertices settled across topologies)
    # ------------------------------------------------------------------
    explore_specs = [
        ("grid_102k_k5_local", "Grid 102k · k=5 local", "#0072B2"),
        ("grid_102k_k10_local", "Grid 102k · k=10 local", "#0072B2"),
        ("ba_65k_k5_local", "BA 65k · k=5 local", "#009E73"),
        ("ba_65k_k5_hub", "BA 65k · k=5 near hub", "#009E73"),
        ("clustered_16k_k5_intra", "Clustered 16k · 1 comm.", "#E69F00"),
        ("ba_65k_k5_random", "BA 65k · k=5 random", "#64748B"),
        ("clustered_16k_k5_5comm", "Clustered 16k · 5 comm.", "#E69F00"),
        ("grid_102k_k5_spread", "Grid 102k · k=5 spread", "#64748B"),
    ]
    # Plot top-to-bottom in ascending exploration order.
    explore_specs = list(reversed(explore_specs))
    y_pos = np.arange(len(explore_specs))
    pcts = [local_by_name[key]["settled_pct"] for key, _, _ in explore_specs]
    colors = [c for _, _, c in explore_specs]
    ylabels = [lbl for _, lbl, _ in explore_specs]

    ax_c.barh(y_pos, pcts, height=0.62, color=colors, zorder=3)
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.004, 4200.0)
    ax_c.set_ylim(-0.6, len(explore_specs) - 0.15)
    ax_c.set_xticks([0.01, 0.1, 1, 10, 100])
    ax_c.set_xticklabels(["0.01%", "0.1%", "1%", "10%", "100%"])
    ax_c.xaxis.set_minor_locator(mticker.NullLocator())
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(ylabels, fontsize=8.3)
    ax_c.set_xlabel("Vertices settled (% of graph, log scale)")
    ax_c.set_title("(c) Vertices Explored Before Early Stop", pad=10)

    ax_c.axvline(100.0, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)
    ax_c.text(
        130.0,
        len(explore_specs) - 1.0,
        "Full Mehlhorn\n(100%)",
        ha="left",
        va="center",
        fontsize=7.6,
        color="#475569",
    )

    for idx, (key, _, _) in enumerate(explore_specs):
        row = local_by_name[key]
        pct = row["settled_pct"]
        settled = row["settled_vertices"]
        total = row["num_nodes"]
        pct_str = f"{pct:.3f}%" if pct < 0.05 else (f"{pct:.2f}%" if pct < 1.0 else f"{pct:.1f}%")
        ax_c.text(
            pct * 1.25,
            idx,
            f"{pct_str} ({settled:,} / {_fmt_k(total)})",
            va="center",
            ha="left",
            fontsize=7.7,
            color="#1E293B",
        )

    fig.suptitle(
        "SteinerX Mandatory-Terminal Steiner Tree: Early-Terminating Mehlhorn Performance",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.012,
        _detect_metadata(nx_rows),
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#64748B",
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.835, bottom=0.165, wspace=0.44)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "assets" / "benchmark_mehlhorn.png",
        help="Destination PNG path (default: assets/benchmark_mehlhorn.png).",
    )
    parser.add_argument(
        "--nx-json",
        type=Path,
        default=None,
        help="Optional pre-recorded NDJSON from benchmarks/bench_mehlhorn.py --json.",
    )
    parser.add_argument(
        "--local-json",
        type=Path,
        default=None,
        help="Optional pre-recorded NDJSON from localized_mehlhorn --features bench-internals -- --bench --json.",
    )
    args = parser.parse_args()

    nx_rows = (
        _parse_ndjson(args.nx_json.read_text()) if args.nx_json else _run_nx_bench()
    )
    local_rows = (
        _parse_ndjson(args.local_json.read_text())
        if args.local_json
        else _run_local_bench()
    )
    render_figure(nx_rows, local_rows, args.output)
    print(f"Wrote {args.output}")
    for r in nx_rows:
        print(
            f"  NX {r['workload']}: nx={r['nx_median_ms']:.2f}ms "
            f"sx1={r['sx_median_ms']:.3f}ms ({r['speedup_1w']:.1f}x) "
            f"batch4w={r['batch_w4_ms']:.2f}ms ({r['batch_scaling_4w']:.2f}x vs 1w, "
            f"{r['speedup_4w_effective']:.0f}x vs nx) diff={r['max_cost_diff']:.2e}"
        )


if __name__ == "__main__":
    main()
