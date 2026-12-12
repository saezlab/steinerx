"""Compare native strong pruning on identical SteinerX and pcst_fast workloads."""

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

from run_reference import BENCHMARK_DIR, COMPILER_FLAGS, REFERENCE_COMMIT, checked_reference


PROJECT_DIR = BENCHMARK_DIR.parent
RUNS = 7
CASE_FIELDS = ("graph_nodes", "candidate_nodes", "candidate_edges", "warmups", "samples", "objective")


def build_rust(target_dir):
    messages = subprocess.check_output(
        [
            "cargo", "bench", "--locked", "--no-run", "--bench", "strong_prune",
            "--target-dir", str(target_dir), "--message-format=json",
        ],
        cwd=PROJECT_DIR,
        text=True,
    )
    for line in messages.splitlines():
        message = json.loads(line)
        if message.get("reason") == "compiler-artifact":
            if message["target"]["name"] == "strong_prune" and message["executable"]:
                return message["executable"]
    raise RuntimeError("Cargo did not report the strong pruning benchmark executable")


def build_cpp(reference, directory, compiler):
    """Expose the pinned pruning stage in temporary copies of the reference files."""
    source_dir = reference / "src"
    header = (source_dir / "pcst_fast.h").read_text()
    source = (source_dir / "pcst_fast.cc").read_text()
    header = header.replace(
        "void (*output_function_)(const char*));",
        """void (*output_function_)(const char*), bool pruning_only = false);

  void set_pruning_candidate(const std::vector<int>& nodes,
                             const std::vector<int>& candidate_edges) {
    node_good.assign(prizes.size(), false);
    for (int node : nodes) node_good[node] = true;
    phase2_result = candidate_edges;
  }

  bool benchmark_strong_pruning(std::vector<int>* result_nodes,
                                std::vector<int>* result_edges);""",
        1,
    )
    source = source.replace(
        "void (*output_function_)(const char*))",
        "void (*output_function_)(const char*), bool pruning_only)",
        1,
    )
    source = source.replace(
        "    edge_parts.resize(2 * edges.size());",
        """    if (pruning_only) {
      node_deleted.resize(prizes.size(), false);
      return;
    }
    edge_parts.resize(2 * edges.size());""",
        1,
    )

    # Keep the stage's original adjacency setup and the body of its strong-pruning branch.
    adjacency = source.index("  vector<int> phase3_result;")
    branch = source.index("  if (pruning == kGWPruning)", adjacency)
    strong = source.index("  } else if (pruning == kStrongPruning) {\n", branch)
    body = source.index("\n", strong) + 1
    end = source.index("    return true;\n", body) + len("    return true;\n")
    entry = (
        "bool PCSTFast::benchmark_strong_pruning(vector<int>* result_nodes, "
        "vector<int>* result_edges) {\n"
        + source[adjacency:branch] + source[body:end] + "}\n\n"
    )
    insertion = source.index("void PCSTFast::label_final_component(")
    cpp_source = directory / "pcst_fast.cc"
    (directory / "pcst_fast.h").write_text(header)
    cpp_source.write_text(source[:insertion] + entry + source[insertion:])
    binary = directory / "strong_prune_reference"
    subprocess.run(
        [
            compiler, *COMPILER_FLAGS, "-I", str(directory), "-I", str(source_dir),
            str(BENCHMARK_DIR / "strong_prune_driver.cc"), str(cpp_source), "-o", str(binary),
        ],
        check=True,
    )
    return binary


def benchmark(command, workload=None):
    output = subprocess.check_output(command, input=workload, text=True)
    rows = list(csv.DictReader(output.splitlines()))
    if not rows:
        raise RuntimeError(f"benchmark returned no measurements: {command[0]}")
    cases = {row["workload"]: row for row in rows}
    if len(cases) != len(rows):
        raise RuntimeError(f"benchmark repeated a workload name: {command[0]}")
    return cases


def summarize(runs):
    medians = [int(run["median_ns"]) for run in runs]
    return {
        "median_ns": statistics.median(medians),
        "median_p95_ns": statistics.median(int(run["p95_ns"]) for run in runs),
        "run_medians_ns": medians,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=PROJECT_DIR.parent / "pcst_fast")
    args = parser.parse_args()
    try:
        reference = checked_reference(args.reference)
    except ValueError as error:
        parser.error(str(error))

    compiler = os.environ.get("CXX", "c++")
    metadata = {
        "pcst_fast_commit": REFERENCE_COMMIT,
        "cxx": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "cxx_flags": COMPILER_FLAGS,
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "host": platform.platform(),
    }
    with tempfile.TemporaryDirectory(prefix="steinerx-pruning-") as temp_dir:
        directory = Path(temp_dir)
        rust = build_rust(directory / "target")
        cpp = build_cpp(reference, directory, compiler)
        workload = subprocess.check_output([rust, "--emit-workload"], text=True)
        measurements = {"pcst_fast": [], "steinerx": []}
        commands = {"pcst_fast": ([cpp], workload), "steinerx": ([rust, "--bench"], None)}
        for iteration in range(RUNS):
            order = list(commands) if iteration % 2 == 0 else list(reversed(commands))
            for name in order:
                command, input_data = commands[name]
                measurements[name].append(benchmark(command, input_data))

    expected_cases = measurements["steinerx"][0]
    for backend, runs in measurements.items():
        for run in runs:
            if run.keys() != expected_cases.keys():
                raise RuntimeError(f"{backend} returned different benchmark workload names")
            for name, result in run.items():
                for field in CASE_FIELDS:
                    if float(result[field]) != float(expected_cases[name][field]):
                        raise RuntimeError(f"{backend} {name} has a different {field}: {result[field]}")

    for name, case in expected_cases.items():
        results = {
            backend: summarize([run[name] for run in runs])
            for backend, runs in measurements.items()
        }
        print(json.dumps({
            **metadata,
            "workload": name,
            **{field: int(case[field]) for field in CASE_FIELDS if field != "objective"},
            "objective": float(case["objective"]),
            "runs": RUNS,
            **results,
            "speedup": results["pcst_fast"]["median_ns"] / results["steinerx"]["median_ns"],
        }))


if __name__ == "__main__":
    main()
