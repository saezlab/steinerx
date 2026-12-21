use std::{fs, path::Path, process::Command};

#[cfg(feature = "petgraph")]
use std::{
    env,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn cargo_manifest_declares_msrv_metadata_and_allowlist() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = fs::read_to_string(manifest_dir.join("Cargo.toml"))
        .expect("root Cargo.toml must be readable");

    for expected in [
        r#"rust-version = "1.85""#,
        r#"license = "MIT""#,
        r#"readme = "README.md""#,
        r#"repository = "https://github.com/saezlab/steinerx""#,
        "description =",
        "keywords =",
        "categories =",
        "include = [",
        "default = []",
        r#"petgraph = ["dep:petgraph"]"#,
    ] {
        assert!(
            manifest.contains(expected),
            "Cargo.toml missing expected entry: {expected}"
        );
    }

    for bench in ["strong_prune", "full_solve", "localized_mehlhorn"] {
        assert!(
            manifest.contains(&format!(r#"name = "{bench}""#)),
            "Cargo.toml missing [[bench]] entry for {bench}"
        );
        assert!(
            manifest_dir
                .join("benches")
                .join(format!("{bench}.rs"))
                .is_file(),
            "missing bench source file for {bench}"
        );
    }
}

#[test]
fn cargo_package_list_contains_only_crate_deliverables() {
    let cargo = env!("CARGO");
    let manifest_dir = env!("CARGO_MANIFEST_DIR");

    let output = Command::new(cargo)
        .args([
            "package",
            "--list",
            "-p",
            "steinerx",
            "--offline",
            "--allow-dirty",
        ])
        .current_dir(manifest_dir)
        .output()
        .expect("failed to invoke cargo package --list");

    assert!(
        output.status.success(),
        "cargo package --list failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let files: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| line.trim().replace('\\', "/"))
        .filter(|line| !line.is_empty())
        .collect();

    for required in [
        "Cargo.toml",
        "LICENSE",
        "NOTICE",
        "README.md",
        "src/lib.rs",
        "benches/strong_prune.rs",
        "benches/full_solve.rs",
        "benches/localized_mehlhorn.rs",
        "tests/public_api.rs",
        "tests/packaging.rs",
        "tests/petgraph_adapter.rs",
    ] {
        assert!(
            files.iter().any(|entry| entry == required),
            "cargo package --list missing required deliverable {required}; got:\n{}",
            files.join("\n")
        );
    }

    for forbidden_exact in [
        "AGENTS.md",
        "pixi.toml",
        "pixi.lock",
        "pyproject.toml",
        "tests/test_python_api.py",
        "tests/test_rustworkx.py",
    ] {
        assert!(
            !files.iter().any(|entry| entry == forbidden_exact),
            "cargo package --list unexpectedly included {forbidden_exact}"
        );
    }

    for forbidden_prefix in [
        "python/",
        "benchmarks/",
        "examples/",
        "assets/",
        ".github/",
        "private/",
        "docs/",
    ] {
        assert!(
            !files
                .iter()
                .any(|entry| entry.starts_with(forbidden_prefix)),
            "cargo package --list unexpectedly included files under {forbidden_prefix}"
        );
    }

    for forbidden_ext in [".py", ".cc", ".ipynb"] {
        assert!(
            !files.iter().any(|entry| entry.ends_with(forbidden_ext)),
            "cargo package --list unexpectedly included {forbidden_ext} file"
        );
    }
}

#[cfg(feature = "petgraph")]
struct TempDirGuard(PathBuf);

#[cfg(feature = "petgraph")]
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(feature = "petgraph")]
#[test]
fn external_downstream_cargo_consumer_compiles_and_runs_readme_examples() {
    let cargo = env!("CARGO");
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock after UNIX_EPOCH")
        .as_nanos();
    let root = env::temp_dir().join(format!(
        "steinerx-consumer-smoke-{}-{stamp}",
        std::process::id()
    ));
    let _guard = TempDirGuard(root.clone());

    let src_dir = root.join("src");
    fs::create_dir_all(&src_dir).expect("create temp consumer crate");

    let steinerx_path = manifest_dir
        .canonicalize()
        .expect("canonicalize manifest dir");
    let steinerx_path_toml = steinerx_path.to_string_lossy().replace('\\', "/");

    let cargo_toml = format!(
        r#"[package]
name = "steinerx-consumer-smoke"
version = "0.1.0"
edition = "2024"

[workspace]

[dependencies]
steinerx = {{ path = "{steinerx_path_toml}", features = ["petgraph"] }}
petgraph = "0.8"
"#
    );
    fs::write(root.join("Cargo.toml"), cargo_toml).expect("write consumer Cargo.toml");

    let lockfile = manifest_dir.join("Cargo.lock");
    if lockfile.is_file() {
        fs::copy(&lockfile, root.join("Cargo.lock")).expect("copy workspace Cargo.lock");
    }

    let main_rs = r#"use std::sync::Arc;
use petgraph::graph::UnGraph;
use steinerx::{Graph, PetgraphSnapshot, Pruning, Solver, steiner_tree};

fn run_standalone_example() -> Result<(), Box<dyn std::error::Error>> {
    let graph = Arc::new(Graph::new(
        4,
        vec![[0, 1], [1, 2], [2, 3], [0, 3]],
        vec![1.0, 1.5, 1.0, 4.0],
    )?);
    let mut solver = Solver::new(Arc::clone(&graph));

    let pcst = solver.prize_collecting_tree_sparse(&[(0, 5.0), (2, 5.0)], None, Pruning::Strong)?;
    assert_eq!(pcst.node_indices(), &[0, 1, 2]);
    assert_eq!(pcst.objective(), 2.5);

    let st = steiner_tree(graph, &[0, 2, 3])?;
    assert_eq!(st.objective(), 3.5);
    Ok(())
}

fn run_petgraph_example() -> Result<(), Box<dyn std::error::Error>> {
    let mut g = UnGraph::<&str, f64>::new_undirected();
    let a = g.add_node("A");
    let b = g.add_node("B");
    let c = g.add_node("C");
    let e1 = g.add_edge(a, b, 1.0);
    let e2 = g.add_edge(b, c, 1.5);

    let snap = PetgraphSnapshot::from_graph(&g, |&cost| cost)?;
    let terminals = snap.map_terminals([a, c]).expect("nodes in snapshot");
    let sol = steiner_tree(Arc::clone(snap.graph_arc()), &terminals)?;
    let (nodes, mut edges) = snap.map_solution(&sol)?;
    edges.sort_unstable();
    assert_eq!(nodes, vec![a, b, c]);
    assert_eq!(edges, vec![e1, e2]);
    assert_eq!(sol.objective(), 2.5);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_standalone_example()?;
    run_petgraph_example()?;
    Ok(())
}
"#;
    fs::write(src_dir.join("main.rs"), main_rs).expect("write consumer src/main.rs");

    let target_dir = root.join("target");
    let output = Command::new(cargo)
        .args(["run", "--offline"])
        .current_dir(&root)
        .env("CARGO_TARGET_DIR", &target_dir)
        .output()
        .expect("failed to invoke cargo run on downstream consumer");

    assert!(
        output.status.success(),
        "external downstream consumer smoke test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
