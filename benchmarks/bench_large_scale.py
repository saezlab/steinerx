"""Large-scale undirected & directed biological scalability frontier benchmark.

Orchestrates isolated subprocess runs of the native Rust ``scale_frontier``
benchmark binary across million-edge biological topologies, prize regimes,
planted-pathway ground-truth recovery tests, and the real human STRING v12.0
interactome (CC BY 4.0, downloaded on demand into gitignored ``benchmarks/data/``).

Each (topology, scale, regime, root_mode) runs in its own fresh process so
OS ``getrusage`` peak RSS and ``task_info``/``statm`` graph RSS are uncontaminated,
and curves stop automatically once a point exceeds ``--timeout`` or ``--max-rss-mb``.

Usage:
    # Synthetic biological frontier (undirected + directed + regimes + planted):
    pixi run python benchmarks/bench_large_scale.py --suites undirected,directed,regimes,planted

    # Include real human STRING v12.0 (downloads ~70 MB on demand, CC BY 4.0):
    pixi run python benchmarks/bench_large_scale.py --suites all
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import struct
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data" / "string_v12"
RESULTS_ROOT = REPO_ROOT / "benchmarks" / "results"

STRING_V12_URL = (
    "https://stringdb-downloads.org/download/protein.links.v12.0/"
    "9606.protein.links.v12.0.txt.gz"
)
STRING_V12_FILENAME = "9606.protein.links.v12.0.txt.gz"
BIN_MAGIC = b"SXEDGE1\0"


def get_host_info() -> dict[str, Any]:
    mem_gb: float | None = None
    cpu_model = platform.processor() or platform.machine()
    try:
        if sys.platform == "darwin":
            raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            mem_gb = round(int(raw) / (1024**3), 1)
            cpu_model = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        elif Path("/proc/meminfo").exists():
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    mem_gb = round(int(line.split()[1]) / (1024**2), 1)
                    break
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "cpu": cpu_model,
        "cpu_count": os.cpu_count(),
        "ram_gb": mem_gb,
        "python": platform.python_version(),
    }


def build_rust_bench_binary() -> Path:
    """Compile `benches/scale_frontier.rs` in optimized bench profile and return executable path."""
    cmd = [
        "cargo",
        "bench",
        "--bench",
        "scale_frontier",
        "--no-run",
        "--message-format=json",
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cargo bench build failed:\n{proc.stderr}")
    exe_path: Path | None = None
    for line in proc.stdout.splitlines():
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if (
            msg.get("reason") == "compiler-artifact"
            and msg.get("target", {}).get("name") == "scale_frontier"
            and msg.get("executable")
        ):
            exe_path = Path(msg["executable"])
    if exe_path is None or not exe_path.exists():
        raise RuntimeError("Could not locate compiled scale_frontier binary from cargo output.")
    return exe_path


def run_rust_case(
    exe: Path,
    args: list[str],
    *,
    timeout_s: float,
    label: str,
) -> dict[str, Any]:
    """Run one isolated scale_frontier subprocess with wall-clock timeout."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(exe), *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "label": label,
            "args": args,
            "timeout_s": timeout_s,
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    if proc.returncode != 0:
        return {
            "status": "error",
            "label": label,
            "args": args,
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[-500:],
        }

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        return {
            "status": "error",
            "label": label,
            "args": args,
            "stderr": f"No JSON output. stdout={proc.stdout[-300:]}",
        }
    row = json.loads(lines[-1])
    row["status"] = "ok"
    row["label"] = label
    return row


def fmt_int(v: int) -> str:
    if v >= 1_000_000:
        return f"{v / 1_000_000:.2f}M"
    if v >= 1_000:
        return f"{v / 1_000:.1f}k"
    return str(v)


def fmt_ms(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{ms:.1f}ms"


# ---------------------------------------------------------------------------
# STRING v12.0 on-demand downloader & binary cache
# ---------------------------------------------------------------------------


def ensure_string_v12_downloaded() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    gz_path = DATA_DIR / STRING_V12_FILENAME
    if gz_path.exists() and gz_path.stat().st_size > 10_000_000:
        return gz_path

    print(
        f"Downloading STRING v12.0 human protein links (CC BY 4.0) from:\n"
        f"  {STRING_V12_URL}\n"
        f"  -> {gz_path}"
    )
    tmp_path = gz_path.with_suffix(".gz.part")
    urllib.request.urlretrieve(STRING_V12_URL, tmp_path)
    tmp_path.replace(gz_path)
    print(f"Downloaded {gz_path.stat().st_size / (1024**2):.1f} MB.")
    return gz_path


def build_string_bins(
    gz_path: Path, cutoffs: list[int]
) -> dict[int, tuple[Path, int, int]]:
    """Parse STRING v12.0 once and cache compact `SXEDGE1` binary files per cutoff.

    Deduplicates symmetric `(A, B)` / `(B, A)` pairs, maps protein IDs to dense
    `0..n-1`, and assigns biologically standard `-log(combined_score / 1000.0)`
    edge costs.
    """
    needed = []
    out: dict[int, tuple[Path, int, int]] = {}
    for c in cutoffs:
        p = DATA_DIR / f"string_9606_v12_ge{c}.bin"
        meta_p = DATA_DIR / f"string_9606_v12_ge{c}.json"
        if p.exists() and meta_p.exists():
            meta = json.loads(meta_p.read_text())
            out[c] = (p, int(meta["n"]), int(meta["m"]))
        else:
            needed.append(c)

    if not needed:
        return out

    min_cut = min(needed)
    print(f"Parsing {gz_path.name} (cutoffs={needed}, min={min_cut})...")
    t0 = time.perf_counter()

    # Read unique undirected edges (keep a < b on raw protein strings for O(1) dedup!).
    protein_to_id: dict[str, int] = {}
    u_list: list[int] = []
    v_list: list[int] = []
    s_list: list[int] = []

    with gzip.open(gz_path, "rt", encoding="ascii") as fh:
        header = fh.readline()
        assert "protein1" in header, f"Unexpected STRING header: {header!r}"
        for line in fh:
            p1, p2, sc_str = line.split()
            if p1 >= p2:
                # STRING lists both (p1, p2) and (p2, p1) with identical combined_score.
                continue
            sc = int(sc_str)
            if sc < min_cut:
                continue
            uid = protein_to_id.get(p1)
            if uid is None:
                uid = len(protein_to_id)
                protein_to_id[p1] = uid
            vid = protein_to_id.get(p2)
            if vid is None:
                vid = len(protein_to_id)
                protein_to_id[p2] = vid
            u_list.append(uid)
            v_list.append(vid)
            s_list.append(sc)

    u_arr = np.asarray(u_list, dtype=np.uint32)
    v_arr = np.asarray(v_list, dtype=np.uint32)
    s_arr = np.asarray(s_list, dtype=np.int32)
    del u_list, v_list, s_list
    n_total = len(protein_to_id)
    print(
        f"Parsed {n_total:,} proteins and {len(u_arr):,} unique undirected edges "
        f"in {time.perf_counter() - t0:.1f}s."
    )

    for c in needed:
        mask = s_arr >= c
        ep = np.empty((int(mask.sum()), 2), dtype=np.uint32)
        ep[:, 0] = u_arr[mask]
        ep[:, 1] = v_arr[mask]
        probs = np.clip(s_arr[mask].astype(np.float64) / 1000.0, 1e-4, 0.9999)
        costs = -np.log(probs)

        bin_path = DATA_DIR / f"string_9606_v12_ge{c}.bin"
        meta_path = DATA_DIR / f"string_9606_v12_ge{c}.json"
        with open(bin_path, "wb") as bf:
            bf.write(BIN_MAGIC)
            bf.write(struct.pack("<II", n_total, len(ep)))
            bf.write(np.ascontiguousarray(ep, dtype="<u4").tobytes())
            bf.write(np.ascontiguousarray(costs, dtype="<f8").tobytes())
        meta_path.write_text(
            json.dumps(
                {
                    "source": "STRING v12.0 (9606.protein.links.v12.0.txt.gz)",
                    "license": "CC BY 4.0",
                    "score_cutoff": c,
                    "cost_transform": "-log(combined_score / 1000.0)",
                    "n": n_total,
                    "m": int(len(ep)),
                },
                indent=2,
            )
        )
        out[c] = (bin_path, n_total, int(len(ep)))
        print(f"  Cached {bin_path.name}: n={n_total:,}, m={len(ep):,}")

    return out


def build_string_bidir_bin(undir_bin: Path, cutoff: int) -> Path:
    """Expand an undirected STRING binary into an antiparallel directed binary."""
    dir_bin = DATA_DIR / f"string_9606_v12_ge{cutoff}_bidir.bin"
    if dir_bin.exists():
        return dir_bin
    with open(undir_bin, "rb") as fh:
        magic = fh.read(8)
        assert magic == BIN_MAGIC
        n, m = struct.unpack("<II", fh.read(8))
        ep = np.frombuffer(fh.read(m * 8), dtype="<u4").reshape(m, 2)
        costs = np.frombuffer(fh.read(m * 8), dtype="<f8")
    ep_dir = np.vstack([ep, ep[:, ::-1]])
    costs_dir = np.concatenate([costs, costs])
    with open(dir_bin, "wb") as bf:
        bf.write(BIN_MAGIC)
        bf.write(struct.pack("<II", n, len(ep_dir)))
        bf.write(np.ascontiguousarray(ep_dir, dtype="<u4").tobytes())
        bf.write(np.ascontiguousarray(costs_dir, dtype="<f8").tobytes())
    return dir_bin


def run_string_python_check(bin_path: Path, cutoff: int, timeout_s: float) -> dict[str, Any]:
    """Run an isolated Python API benchmark on a cached STRING binary."""
    code = f"""
import json, resource, struct, sys, time
import numpy as np
from steinerx import Graph, Solver

with open({str(bin_path)!r}, "rb") as fh:
    assert fh.read(8) == b"SXEDGE1\\x00"
    n, m = struct.unpack("<II", fh.read(8))
    ep = np.frombuffer(fh.read(m * 8), dtype="<u4").reshape(m, 2).copy()
    costs = np.frombuffer(fh.read(m * 8), dtype="<f8").copy()

t0 = time.perf_counter()
g = Graph.from_arrays(ep, edge_costs=costs, num_nodes=n)
solver = Solver(g)
_ = solver.multi_source_distances(sources=[0], targets=[1 if n > 1 else 0], cutoff=0.0)
build_ms = (time.perf_counter() - t0) * 1e3

rng = np.random.Generator(np.random.PCG64(42))
mean_c = float(costs.mean())

# Sparse 500-gene omics query
chosen = rng.choice(n, size=500, replace=False)
p_sparse = {{int(v): float(np.clip(rng.lognormal(0.6, 0.85), 0.2, 18.0) * mean_c) for v in chosen}}
t0 = time.perf_counter()
sol_s = solver.prize_collecting_tree(prizes=p_sparse)
sparse_cold_ms = (time.perf_counter() - t0) * 1e3
t0 = time.perf_counter()
sol_s2 = solver.prize_collecting_tree(prizes=p_sparse)
sparse_warm_ms = (time.perf_counter() - t0) * 1e3

# Dense 100% genome-wide query
p_dense = rng.uniform(0.2, 1.8, size=n).astype(np.float64) * mean_c
t0 = time.perf_counter()
sol_d = solver.prize_collecting_tree(prizes=p_dense)
dense_ms = (time.perf_counter() - t0) * 1e3

raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_mb = raw_rss / (1024**2) if sys.platform == "darwin" else raw_rss / 1024.0
print(json.dumps({{
    "kind": "string_python",
    "topology": f"string_v12_ge{cutoff}",
    "n": n, "m": m,
    "build_ms": round(build_ms, 2),
    "sparse_cold_ms": round(sparse_cold_ms, 2),
    "sparse_warm_ms": round(sparse_warm_ms, 2),
    "dense_ms": round(dense_ms, 2),
    "peak_rss_mb": round(peak_mb, 2),
    "sparse_nodes": len(sol_s.nodes),
    "dense_nodes": len(sol_d.nodes),
}}))
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "kind": "string_python", "cutoff": cutoff}
    if proc.returncode != 0:
        return {
            "status": "error",
            "kind": "string_python",
            "cutoff": cutoff,
            "stderr": proc.stderr.strip()[-400:],
        }
    row = json.loads(proc.stdout.strip().splitlines()[-1])
    row["status"] = "ok"
    return row


# ---------------------------------------------------------------------------
# Suite definitions
# ---------------------------------------------------------------------------


def suite_undirected(
    exe: Path, preset: str, timeout_s: float, max_rss_mb: float, seed: int
) -> list[dict[str, Any]]:
    print("\n=== Suite 1: Undirected Biological Frontier (up to 20M edges) ===")
    header = (
        f"{'Topology':<22} {'Regime':<13} {'n':>8} {'m':>8} {'Build':>8} "
        f"{'Cold':>9} {'WarmMed':>9} {'GraphMB':>8} {'PeakMB':>8} {'B/edge':>7} {'SelN':>7}"
    )
    print(header)
    print("-" * len(header))

    if preset == "quick":
        curves = [
            ("bio_ppi_scalefree", "sparse_20", [(20_000, 100_000), (200_000, 1_000_000), (1_000_000, 5_000_000), (2_000_000, 10_000_000)]),
            ("bio_ppi_scalefree", "omics_500", [(20_000, 100_000), (200_000, 1_000_000), (1_000_000, 5_000_000), (2_000_000, 10_000_000)]),
            ("bio_ppi_scalefree", "dense_100pct", [(20_000, 100_000), (200_000, 1_000_000), (1_000_000, 5_000_000), (2_000_000, 10_000_000)]),
            ("bio_ppi_scalefree", "mandatory_20", [(200_000, 1_000_000), (1_000_000, 5_000_000), (2_000_000, 10_000_000)]),
            ("bio_modular_pathways", "omics_500", [(250_000, 1_000_000), (1_250_000, 5_000_000), (2_500_000, 10_000_000)]),
            ("bio_dense_ppi", "omics_500", [(20_000, 200_000), (20_000, 1_000_000), (20_000, 5_000_000), (20_000, 10_000_000)]),
            ("bio_dense_ppi", "dense_100pct", [(20_000, 200_000), (20_000, 1_000_000), (20_000, 5_000_000), (20_000, 10_000_000)]),
        ]
    else:
        curves = [
            ("bio_ppi_scalefree", "sparse_20", [(20_000, 100_000), (100_000, 500_000), (200_000, 1_000_000), (1_000_000, 5_000_000), (2_000_000, 10_000_000), (4_000_000, 20_000_000)]),
            ("bio_ppi_scalefree", "omics_500", [(20_000, 100_000), (100_000, 500_000), (200_000, 1_000_000), (1_000_000, 5_000_000), (2_000_000, 10_000_000), (4_000_000, 20_000_000)]),
            ("bio_ppi_scalefree", "dense_25pct", [(100_000, 500_000), (200_000, 1_000_000), (1_000_000, 5_000_000), (2_000_000, 10_000_000), (4_000_000, 20_000_000)]),
            ("bio_ppi_scalefree", "dense_100pct", [(20_000, 100_000), (100_000, 500_000), (200_000, 1_000_000), (1_000_000, 5_000_000), (2_000_000, 10_000_000), (4_000_000, 20_000_000)]),
            ("bio_ppi_scalefree", "mandatory_20", [(200_000, 1_000_000), (1_000_000, 5_000_000), (2_000_000, 10_000_000), (4_000_000, 20_000_000)]),
            ("bio_modular_pathways", "omics_500", [(250_000, 1_000_000), (1_250_000, 5_000_000), (2_500_000, 10_000_000), (4_000_000, 16_000_000)]),
            ("bio_modular_pathways", "dense_25pct", [(250_000, 1_000_000), (1_250_000, 5_000_000), (2_500_000, 10_000_000)]),
            ("bio_dense_ppi", "omics_500", [(20_000, 200_000), (20_000, 1_000_000), (20_000, 3_000_000), (20_000, 6_860_000), (20_000, 10_000_000)]),
            ("bio_dense_ppi", "dense_100pct", [(20_000, 200_000), (20_000, 1_000_000), (20_000, 3_000_000), (20_000, 6_860_000), (20_000, 10_000_000)]),
        ]

    rows: list[dict[str, Any]] = []
    for topo, regime, sizes in curves:
        for n, m in sizes:
            if regime in ("dense_25pct", "dense_100pct") and m >= 5_000_000:
                q = 1
            elif m >= 5_000_000:
                q = 2
            else:
                q = 3
            row = run_rust_case(
                exe,
                [
                    "--kind", "undirected",
                    "--topology", topo,
                    "--n", str(n),
                    "--m", str(m),
                    "--regime", regime,
                    "--queries", str(q),
                    "--seed", str(seed),
                ],
                timeout_s=timeout_s,
                label=f"undir:{topo}:{regime}:{m}",
            )
            row["suite"] = "undirected"
            rows.append(row)
            if row["status"] != "ok":
                print(f"{topo:<22} {regime:<13} {fmt_int(n):>8} {fmt_int(m):>8}  --> {row['status'].upper()} (stopped curve)")
                break
            print(
                f"{topo:<22} {regime:<13} {fmt_int(row['n']):>8} {fmt_int(row['m']):>8} "
                f"{fmt_ms(row['graph_build_ms']):>8} {fmt_ms(row['cold_ms']):>9} "
                f"{fmt_ms(row['warm_median_ms']):>9} {row['rss_graph_mb']:>8.1f} "
                f"{row['peak_rss_mb']:>8.1f} {row['bytes_per_edge_peak']:>7.0f} "
                f"{row['selected_nodes']:>7}"
            )
            if row["peak_rss_mb"] > max_rss_mb or row["cold_ms"] > timeout_s * 1000.0 * 0.85:
                print(f"  [frontier cap reached for {topo}/{regime}: peak={row['peak_rss_mb']:.0f}MB, cold={row['cold_ms']/1000:.1f}s]")
                break
    return rows


def suite_directed(
    exe: Path, preset: str, timeout_s: float, max_rss_mb: float, seed: int
) -> list[dict[str, Any]]:
    print("\n=== Suite 2: Directed Biological PKN Frontier (Timing, RSS & Dual Gap) ===")
    header = (
        f"{'Topology':<22} {'Regime':<12} {'Root':<6} {'n':>7} {'m':>8} {'Build':>7} "
        f"{'Cold':>9} {'WarmMed':>9} {'PeakMB':>8} {'DualGap':>8} {'SelN':>6}"
    )
    print(header)
    print("-" * len(header))

    if preset == "quick":
        curves = [
            ("bio_signaling_modules", "sparse_20", "fixed", [(20_000, 70_000), (100_000, 350_000), (300_000, 1_100_000), (800_000, 3_000_000)]),
            ("bio_signaling_modules", "omics_200", "fixed", [(20_000, 70_000), (100_000, 350_000), (300_000, 1_100_000), (800_000, 3_000_000)]),
            ("bio_signaling_modules", "omics_200", "cand8", [(20_000, 70_000), (100_000, 350_000), (300_000, 1_100_000)]),
            ("bio_bowtie_pkn", "sparse_20", "fixed", [(10_000, 42_000), (50_000, 210_000), (150_000, 650_000), (400_000, 1_700_000)]),
            ("bio_bowtie_pkn", "omics_200", "fixed", [(10_000, 42_000), (50_000, 210_000), (150_000, 650_000), (400_000, 1_700_000)]),
            ("bio_bowtie_pkn", "omics_200", "cand8", [(10_000, 42_000), (50_000, 210_000), (150_000, 650_000)]),
            ("bio_hybrid_ppi_grn", "sparse_20", "fixed", [(5_000, 37_000), (20_000, 150_000), (60_000, 450_000), (150_000, 1_100_000)]),
            ("bio_hybrid_ppi_grn", "omics_200", "fixed", [(5_000, 37_000), (20_000, 150_000), (60_000, 450_000), (150_000, 1_100_000)]),
            ("bio_hybrid_ppi_grn", "mandatory_20", "fixed", [(5_000, 37_000), (20_000, 150_000), (60_000, 450_000)]),
        ]
    else:
        curves = [
            ("bio_signaling_modules", "sparse_20", "fixed", [(20_000, 70_000), (100_000, 350_000), (300_000, 1_100_000), (800_000, 3_000_000), (1_500_000, 5_500_000)]),
            ("bio_signaling_modules", "omics_200", "fixed", [(20_000, 70_000), (100_000, 350_000), (300_000, 1_100_000), (800_000, 3_000_000), (1_500_000, 5_500_000)]),
            ("bio_signaling_modules", "omics_500", "fixed", [(20_000, 70_000), (100_000, 350_000), (300_000, 1_100_000), (800_000, 3_000_000)]),
            ("bio_signaling_modules", "omics_200", "cand8", [(20_000, 70_000), (100_000, 350_000), (300_000, 1_100_000), (800_000, 3_000_000)]),
            ("bio_signaling_modules", "mandatory_20", "fixed", [(20_000, 70_000), (100_000, 350_000), (300_000, 1_100_000), (800_000, 3_000_000)]),
            ("bio_bowtie_pkn", "sparse_20", "fixed", [(10_000, 42_000), (50_000, 210_000), (150_000, 650_000), (400_000, 1_700_000), (1_000_000, 4_200_000)]),
            ("bio_bowtie_pkn", "omics_200", "fixed", [(10_000, 42_000), (50_000, 210_000), (150_000, 650_000), (400_000, 1_700_000), (1_000_000, 4_200_000)]),
            ("bio_bowtie_pkn", "omics_500", "fixed", [(10_000, 42_000), (50_000, 210_000), (150_000, 650_000), (400_000, 1_700_000)]),
            ("bio_bowtie_pkn", "omics_200", "cand8", [(10_000, 42_000), (50_000, 210_000), (150_000, 650_000), (400_000, 1_700_000)]),
            ("bio_bowtie_pkn", "omics_200", "any16", [(10_000, 42_000), (50_000, 210_000), (150_000, 650_000)]),
            ("bio_bowtie_pkn", "mandatory_20", "fixed", [(10_000, 42_000), (50_000, 210_000), (150_000, 650_000), (400_000, 1_700_000)]),
            ("bio_hybrid_ppi_grn", "sparse_20", "fixed", [(5_000, 37_000), (20_000, 150_000), (60_000, 450_000), (150_000, 1_100_000), (300_000, 2_200_000)]),
            ("bio_hybrid_ppi_grn", "omics_200", "fixed", [(5_000, 37_000), (20_000, 150_000), (60_000, 450_000), (150_000, 1_100_000), (300_000, 2_200_000)]),
            ("bio_hybrid_ppi_grn", "omics_500", "fixed", [(5_000, 37_000), (20_000, 150_000), (60_000, 450_000), (150_000, 1_100_000)]),
            ("bio_hybrid_ppi_grn", "omics_200", "cand8", [(5_000, 37_000), (20_000, 150_000), (60_000, 450_000)]),
            ("bio_hybrid_ppi_grn", "mandatory_20", "fixed", [(5_000, 37_000), (20_000, 150_000), (60_000, 450_000), (150_000, 1_100_000)]),
        ]

    rows: list[dict[str, Any]] = []
    for topo, regime, root_mode, sizes in curves:
        for n, m in sizes:
            q = 2 if (m >= 400_000 or root_mode != "fixed") else 3
            row = run_rust_case(
                exe,
                [
                    "--kind", "directed",
                    "--topology", topo,
                    "--n", str(n),
                    "--m", str(m),
                    "--regime", regime,
                    "--root-mode", root_mode,
                    "--queries", str(q),
                    "--seed", str(seed),
                ],
                timeout_s=timeout_s,
                label=f"dir:{topo}:{regime}:{root_mode}:{m}",
            )
            row["suite"] = "directed"
            rows.append(row)
            if row["status"] != "ok":
                print(
                    f"{topo:<22} {regime:<12} {root_mode:<6} {fmt_int(n):>7} {fmt_int(m):>8} "
                    f"--> {row['status'].upper()} (stopped curve)"
                )
                break
            gap_str = f"{row['dual_gap_lb_pct']:.2f}%" if row["dual_gap_lb_pct"] >= 0 else "—"
            print(
                f"{topo:<22} {regime:<12} {root_mode:<6} {fmt_int(row['n']):>7} {fmt_int(row['m']):>8} "
                f"{fmt_ms(row['graph_build_ms']):>7} {fmt_ms(row['cold_ms']):>9} "
                f"{fmt_ms(row['warm_median_ms']):>9} {row['peak_rss_mb']:>8.1f} "
                f"{gap_str:>8} {row['selected_nodes']:>6}"
            )
            if row["peak_rss_mb"] > max_rss_mb or row["warm_median_ms"] > timeout_s * 1000.0 * 0.7:
                print(f"  [frontier cap reached for {topo}/{regime}/{root_mode}]")
                break
    return rows


def suite_regimes(
    exe: Path, timeout_s: float, seed: int
) -> list[dict[str, Any]]:
    print("\n=== Suite 3: Prize Regime & Phase-Transition (beta) Sweep ===")
    header = (
        f"{'Kind':<10} {'Topology':<22} {'Regime':<13} {'m':>8} "
        f"{'WarmMed':>9} {'PeakMB':>8} {'SelN':>7} {'Coll%':>6} {'DualGap':>8}"
    )
    print(header)
    print("-" * len(header))

    cases = [
        # Undirected 5M edges
        ("undirected", "bio_ppi_scalefree", 500_000, 5_000_000, r)
        for r in ["sparse_20", "omics_500", "omics_2pct", "beta_low", "beta_mid", "beta_high", "dense_25pct", "dense_100pct", "mandatory_20", "mandatory_200"]
    ] + [
        # Directed bowtie ~215k arcs
        ("directed", "bio_bowtie_pkn", 50_000, 215_000, r)
        for r in ["sparse_20", "omics_200", "omics_500", "beta_low", "beta_mid", "beta_high", "mandatory_20", "mandatory_100"]
    ] + [
        # Directed signaling modules ~700k arcs
        ("directed", "bio_signaling_modules", 200_000, 700_000, r)
        for r in ["sparse_20", "omics_200", "omics_500", "beta_low", "beta_mid", "beta_high", "mandatory_20"]
    ]

    rows: list[dict[str, Any]] = []
    for kind, topo, n, m, regime in cases:
        row = run_rust_case(
            exe,
            [
                "--kind", kind,
                "--topology", topo,
                "--n", str(n),
                "--m", str(m),
                "--regime", regime,
                "--queries", "2",
                "--seed", str(seed),
            ],
            timeout_s=timeout_s,
            label=f"regime:{kind}:{topo}:{regime}",
        )
        row["suite"] = "regimes"
        rows.append(row)
        if row["status"] != "ok":
            print(f"{kind:<10} {topo:<22} {regime:<13} {fmt_int(m):>8} --> {row['status'].upper()}")
            continue
        coll = f"{row['prizes_collected_pct']:.0f}%" if "prizes_collected_pct" in row else "—"
        gap = f"{row['dual_gap_lb_pct']:.2f}%" if row.get("dual_gap_lb_pct", -1) >= 0 else "—"
        print(
            f"{kind:<10} {topo:<22} {regime:<13} {fmt_int(row['m']):>8} "
            f"{fmt_ms(row['warm_median_ms']):>9} {row['peak_rss_mb']:>8.1f} "
            f"{row['selected_nodes']:>7} {coll:>6} {gap:>8}"
        )
    return rows


def suite_planted(
    exe: Path, timeout_s: float, seed: int
) -> list[dict[str, Any]]:
    print("\n=== Suite 4: Planted-Pathway Ground-Truth Recovery at Million-Edge Scale ===")
    header = (
        f"{'Kind':<18} {'Topology':<22} {'Mode':<6} {'m':>8} "
        f"{'Solve':>9} {'PeakMB':>8} {'Gap%':>8} {'DualGap':>8} {'NodeF1':>7} {'EdgeF1':>7}"
    )
    print(header)
    print("-" * len(header))

    cases = [
        ("planted_undirected", "bio_ppi_scalefree", "exact", 20_000, 100_000),
        ("planted_undirected", "bio_ppi_scalefree", "exact", 200_000, 1_000_000),
        ("planted_undirected", "bio_ppi_scalefree", "exact", 1_000_000, 5_000_000),
        ("planted_undirected", "bio_ppi_scalefree", "exact", 2_000_000, 10_000_000),
        ("planted_undirected", "bio_ppi_scalefree", "hard", 200_000, 1_000_000),
        ("planted_undirected", "bio_ppi_scalefree", "hard", 1_000_000, 5_000_000),
        ("planted_directed", "bio_signaling_modules", "exact", 30_000, 100_000),
        ("planted_directed", "bio_signaling_modules", "exact", 300_000, 1_000_000),
        ("planted_directed", "bio_signaling_modules", "exact", 800_000, 2_800_000),
        ("planted_directed", "bio_bowtie_pkn", "exact", 25_000, 100_000),
        ("planted_directed", "bio_bowtie_pkn", "exact", 120_000, 500_000),
        ("planted_directed", "bio_bowtie_pkn", "exact", 250_000, 1_050_000),
        ("planted_directed", "bio_bowtie_pkn", "hard", 25_000, 100_000),
        ("planted_directed", "bio_bowtie_pkn", "hard", 120_000, 500_000),
    ]

    rows: list[dict[str, Any]] = []
    for kind, topo, pmode, n, m in cases:
        row = run_rust_case(
            exe,
            [
                "--kind", kind,
                "--topology", topo,
                "--n", str(n),
                "--m", str(m),
                "--planted-mode", pmode,
                "--seed", str(seed),
            ],
            timeout_s=timeout_s,
            label=f"{kind}:{topo}:{pmode}:{m}",
        )
        row["suite"] = "planted"
        rows.append(row)
        if row["status"] != "ok":
            print(f"{kind:<18} {topo:<22} {pmode:<6} {fmt_int(m):>8} --> {row['status'].upper()}")
            continue
        dg = f"{row['dual_gap_lb_pct']:.2f}%" if row["dual_gap_lb_pct"] >= 0 else "—"
        print(
            f"{kind:<18} {topo:<22} {pmode:<6} {fmt_int(row['m']):>8} "
            f"{fmt_ms(row['solve_ms']):>9} {row['peak_rss_mb']:>8.1f} "
            f"{row['gap_vs_planted_pct']:>+7.2f}% {dg:>8} "
            f"{row['node_f1']:>7.3f} {row['edge_f1']:>7.3f}"
        )
    return rows


def suite_string(
    exe: Path, timeout_s: float, seed: int
) -> list[dict[str, Any]]:
    print("\n=== Suite 5: Real Human STRING v12.0 Interactome (CC BY 4.0, up to 6.86M edges) ===")
    gz_path = ensure_string_v12_downloaded()
    cutoffs = [900, 700, 400, 150]
    bins = build_string_bins(gz_path, cutoffs)

    header = (
        f"{'STRING Cut':<18} {'Regime':<13} {'n':>7} {'m':>8} {'Build':>8} "
        f"{'Cold':>9} {'WarmMed':>9} {'GraphMB':>8} {'PeakMB':>8} {'B/edge':>7} {'SelN':>6}"
    )
    print(header)
    print("-" * len(header))

    rows: list[dict[str, Any]] = []
    for c in cutoffs:
        bin_path, _n, _m = bins[c]
        for regime in ["sparse_20", "omics_500", "dense_25pct", "dense_100pct", "mandatory_20"]:
            row = run_rust_case(
                exe,
                [
                    "--kind", "undirected",
                    "--topology", f"string_v12_ge{c}",
                    "--bin", str(bin_path),
                    "--regime", regime,
                    "--queries", "3",
                    "--seed", str(seed),
                ],
                timeout_s=timeout_s,
                label=f"string:ge{c}:{regime}",
            )
            row["suite"] = "string"
            row["score_cutoff"] = c
            rows.append(row)
            if row["status"] != "ok":
                print(f"STRING >= {c:<8} {regime:<13} --> {row['status'].upper()}")
                continue
            print(
                f"STRING >= {c:<8} {regime:<13} {fmt_int(row['n']):>7} {fmt_int(row['m']):>8} "
                f"{fmt_ms(row['graph_build_ms']):>8} {fmt_ms(row['cold_ms']):>9} "
                f"{fmt_ms(row['warm_median_ms']):>9} {row['rss_graph_mb']:>8.1f} "
                f"{row['peak_rss_mb']:>8.1f} {row['bytes_per_edge_peak']:>7.0f} "
                f"{row['selected_nodes']:>6}"
            )

    # Python API end-to-end check on STRING >= 400 and full >= 150 (6.86M edges).
    print("\n--- STRING v12.0 Python API Check (Graph.from_arrays + Solver) ---")
    for c in [700, 400, 150]:
        bin_path, _, _ = bins[c]
        prow = run_string_python_check(bin_path, c, timeout_s=timeout_s)
        prow["suite"] = "string_python"
        rows.append(prow)
        if prow["status"] == "ok":
            print(
                f"Python STRING >= {c:<4} n={prow['n']:,} m={prow['m']:,} | "
                f"build={fmt_ms(prow['build_ms'])} sparse_warm={fmt_ms(prow['sparse_warm_ms'])} "
                f"dense100={fmt_ms(prow['dense_ms'])} peak={prow['peak_rss_mb']:.1f}MB"
            )
        else:
            print(f"Python STRING >= {c:<4} --> {prow['status']}: {prow.get('stderr', '')}")

    # Bidirected DiGraph stress test on STRING >= 900 and >= 700 (antiparallel dense SCC).
    print("\n--- STRING v12.0 Bidirected DiSolver Stress Test (Giant SCC) ---")
    for c in [900, 700]:
        bin_path, _, _ = bins[c]
        dir_bin = build_string_bidir_bin(bin_path, c)
        for regime in ["sparse_20", "omics_200"]:
            drow = run_rust_case(
                exe,
                [
                    "--kind", "directed",
                    "--topology", f"string_v12_bidir_ge{c}",
                    "--bin", str(dir_bin),
                    "--regime", regime,
                    "--root-mode", "fixed",
                    "--queries", "2",
                    "--seed", str(seed),
                ],
                timeout_s=timeout_s,
                label=f"string_dir:ge{c}:{regime}",
            )
            drow["suite"] = "string_directed"
            drow["score_cutoff"] = c
            rows.append(drow)
            if drow["status"] == "ok":
                print(
                    f"DiSolver STRING >= {c:<4} {regime:<10} m={fmt_int(drow['m']):>7} | "
                    f"cold={fmt_ms(drow['cold_ms'])} warm={fmt_ms(drow['warm_median_ms'])} "
                    f"peak={drow['peak_rss_mb']:.1f}MB dual_gap={drow['dual_gap_lb_pct']:.2f}%"
                )
            else:
                print(f"DiSolver STRING >= {c:<4} {regime:<10} --> {drow['status'].upper()}")

    return rows


def build_capacity_summary(host: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """Produce a concise human-readable capacity answer card from measured runs."""
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    lines = [
        f"# SteinerX Large-Scale Capacity Frontier ({host.get('ram_gb', '?')} GB RAM, {host.get('cpu', '?')})",
        "",
    ]

    undir = [r for r in ok_rows if r.get("suite") == "undirected"]
    if undir:
        max_u = max(undir, key=lambda r: r["m"])
        dense_u = [r for r in undir if r["regime"] == "dense_100pct"]
        max_du = max(dense_u, key=lambda r: r["m"]) if dense_u else max_u
        lines.append("## Undirected (`prize_collecting_tree` / `steiner_tree`)")
        lines.append(
            f"- **Largest solved:** `{max_u['topology']}` (`{max_u['regime']}`) — "
            f"**{max_u['n']:,} nodes, {max_u['m']:,} edges** in **{fmt_ms(max_u['warm_median_ms'])}** "
            f"(cold {fmt_ms(max_u['cold_ms'])}), **{max_u['peak_rss_mb']:.0f} MB** peak RSS "
            f"(~{max_u['bytes_per_edge_peak']:.0f} B/edge)."
        )
        lines.append(
            f"- **Largest 100%-dense prize solve:** `{max_du['topology']}` — "
            f"**{max_du['n']:,} nodes, {max_du['m']:,} edges** in **{fmt_ms(max_du['warm_median_ms'])}**, "
            f"**{max_du['peak_rss_mb']:.0f} MB** peak RSS (~{max_du['bytes_per_edge_peak']:.0f} B/edge)."
        )
        lines.append("")

    string_ok = [r for r in ok_rows if r.get("suite") == "string" and r.get("score_cutoff") == 150]
    if string_ok:
        lines.append("## Real Human STRING v12.0 Interactome (19,622 proteins, 6.86M edges)")
        for r in string_ok:
            lines.append(
                f"- `{r['regime']}`: warm **{fmt_ms(r['warm_median_ms'])}** "
                f"(cold {fmt_ms(r['cold_ms'])}), peak **{r['peak_rss_mb']:.0f} MB** "
                f"({r['bytes_per_edge_peak']:.0f} B/edge), {r['selected_nodes']:,} selected nodes."
            )
        lines.append("")

    dir_ok = [r for r in ok_rows if r.get("suite") == "directed"]
    if dir_ok:
        lines.append("## Directed (`prize_collecting_arborescence` / `steiner_arborescence`)")
        for topo in ["bio_signaling_modules", "bio_bowtie_pkn", "bio_hybrid_ppi_grn"]:
            trows = [r for r in dir_ok if r["topology"] == topo and r["root_mode"] == "fixed"]
            if not trows:
                continue
            best = max(trows, key=lambda r: r["m"])
            gaps = [r["dual_gap_lb_pct"] for r in trows if r.get("dual_gap_lb_pct", -1) >= 0]
            med_gap = float(np.median(gaps)) if gaps else -1.0
            lines.append(
                f"- **`{topo}` (fixed root):** up to **{best['n']:,} nodes / {best['m']:,} arcs** "
                f"(`{best['regime']}` in **{fmt_ms(best['warm_median_ms'])}**, **{best['peak_rss_mb']:.0f} MB** peak RSS; "
                f"median certified dual gap **{med_gap:.2f}%** across tested scales)."
            )
        lines.append("")

    planted_ok = [r for r in ok_rows if r.get("suite") == "planted"]
    if planted_ok:
        exact_p = [r for r in planted_ok if r.get("planted_mode") == "exact"]
        if exact_p:
            max_gap = max(abs(r["gap_vs_planted_pct"]) for r in exact_p)
            min_f1 = min(r["edge_f1"] for r in exact_p)
            max_m = max(r["m"] for r in exact_p)
            lines.append("## Planted Global-Optimum Verification")
            lines.append(
                f"- Across **{len(exact_p)}** provable-optimum planted biological graphs up to "
                f"**{max_m:,} edges**: max optimality gap **{max_gap:.4f}%**, min edge recovery F1 **{min_f1:.4f}**."
            )
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suites",
        default="undirected,directed,regimes,planted",
        help="Comma-separated suites: undirected,directed,regimes,planted,string or 'all'",
    )
    parser.add_argument(
        "--preset",
        choices=["quick", "full"],
        default="full",
        help="Scaling ladder depth (quick or full)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Per-subprocess wall-clock timeout in seconds (default: 45s)",
    )
    parser.add_argument(
        "--max-rss-mb",
        type=float,
        default=24_000.0,
        help="Stop advancing a curve if peak RSS exceeds this MB threshold (default: 24000)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    valid_suites = {"undirected", "directed", "regimes", "planted", "string"}
    selected = (
        ["undirected", "directed", "regimes", "planted", "string"]
        if args.suites == "all"
        else [s.strip() for s in args.suites.split(",") if s.strip()]
    )
    unknown = sorted(set(selected) - valid_suites)
    if unknown:
        parser.error(f"Unknown suite(s): {', '.join(unknown)}. Valid: {', '.join(sorted(valid_suites))}, all")

    host = get_host_info()
    print(f"Host: {host['cpu']} | {host['ram_gb']} GB RAM | {host['cpu_count']} cores | {host['platform']}")
    exe = build_rust_bench_binary()
    print(f"Built native frontier binary: {exe}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (RESULTS_ROOT / f"large_scale_{args.preset}_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    if "undirected" in selected:
        all_rows.extend(suite_undirected(exe, args.preset, args.timeout, args.max_rss_mb, args.seed))
    if "directed" in selected:
        all_rows.extend(suite_directed(exe, args.preset, args.timeout, args.max_rss_mb, args.seed))
    if "regimes" in selected:
        all_rows.extend(suite_regimes(exe, args.timeout, args.seed))
    if "planted" in selected:
        all_rows.extend(suite_planted(exe, args.timeout, args.seed))
    if "string" in selected:
        all_rows.extend(suite_string(exe, args.timeout, args.seed))

    (out_dir / "metadata.json").write_text(
        json.dumps(
            {
                "timestamp_utc": ts,
                "preset": args.preset,
                "suites": selected,
                "timeout_s": args.timeout,
                "max_rss_mb": args.max_rss_mb,
                "seed": args.seed,
                "host": host,
            },
            indent=2,
        )
    )
    with open(out_dir / "results.jsonl", "w") as fh:
        for r in all_rows:
            fh.write(json.dumps(r) + "\n")

    summary_md = build_capacity_summary(host, all_rows)
    (out_dir / "summary.md").write_text(summary_md)
    print("\n" + summary_md)
    print(f"Saved results to {out_dir}")


if __name__ == "__main__":
    main()
