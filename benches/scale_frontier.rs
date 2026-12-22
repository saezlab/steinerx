use std::{
    collections::{HashSet, VecDeque},
    env,
    fs::File,
    hint::black_box,
    io::{BufReader, Read},
    sync::Arc,
    time::Instant,
};

use steinerx::{DiGraph, DiSolver, Extractor, Graph, Orientation, Pruning, RootSpec, Solver};

const BIN_MAGIC: &[u8; 8] = b"SXEDGE1\0";

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 RNG (zero external dependencies)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1) with 53-bit precision.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    #[inline]
    fn usize_below(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() as usize) % bound
    }

    /// Standard normal via Box-Muller transform.
    fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Heavy-tailed lognormal draw clipped to [lo, hi].
    fn lognormal_clipped(&mut self, mean: f64, sigma: f64, lo: f64, hi: f64) -> f64 {
        (mean + sigma * self.normal()).exp().clamp(lo, hi)
    }

    /// Fisher-Yates partial shuffle returning `k` distinct elements from `0..n` in O(k) memory.
    fn choose_distinct_range(&mut self, n: usize, k: usize) -> Vec<usize> {
        let k = k.min(n);
        if k == 0 {
            return Vec::new();
        }
        if k * 4 < n {
            let mut chosen = Vec::with_capacity(k);
            let mut seen = HashSet::with_capacity(k * 2);
            while chosen.len() < k {
                let v = self.usize_below(n);
                if seen.insert(v) {
                    chosen.push(v);
                }
            }
            chosen
        } else {
            let mut copy: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = i + self.usize_below(copy.len() - i);
                copy.swap(i, j);
            }
            copy.truncate(k);
            copy
        }
    }

    /// Fisher-Yates partial shuffle returning `k` distinct elements from `pool`.
    fn choose_distinct(&mut self, pool: &[usize], k: usize) -> Vec<usize> {
        let k = k.min(pool.len());
        if k == 0 {
            return Vec::new();
        }
        if k * 4 < pool.len() {
            let mut chosen = Vec::with_capacity(k);
            let mut seen = HashSet::with_capacity(k * 2);
            while chosen.len() < k {
                let v = pool[self.usize_below(pool.len())];
                if seen.insert(v) {
                    chosen.push(v);
                }
            }
            chosen
        } else {
            let mut copy = pool.to_vec();
            for i in 0..k {
                let j = i + self.usize_below(copy.len() - i);
                copy.swap(i, j);
            }
            copy.truncate(k);
            copy
        }
    }
}

/// Precomputed discrete Zipf CDF for O(log n) hub-biased node sampling.
struct ZipfSampler {
    cdf: Vec<f64>,
}

impl ZipfSampler {
    fn new(n: usize, alpha: f64) -> Self {
        let mut cdf = Vec::with_capacity(n);
        let mut acc = 0.0;
        for i in 0..n {
            acc += 1.0 / ((i + 1) as f64).powf(alpha);
            cdf.push(acc);
        }
        if acc > 0.0 {
            for x in &mut cdf {
                *x /= acc;
            }
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        Self { cdf }
    }

    #[inline]
    fn sample(&self, rng: &mut Rng) -> usize {
        let u = rng.next_f64();
        match self.cdf.binary_search_by(|x| x.total_cmp(&u)) {
            Ok(i) | Err(i) => i.min(self.cdf.len() - 1),
        }
    }
}

// ---------------------------------------------------------------------------
// Memory measurement (current RSS + peak RSS via OS primitives)
// ---------------------------------------------------------------------------

#[cfg(all(
    target_pointer_width = "64",
    any(target_os = "macos", target_os = "linux")
))]
fn get_peak_rss_kb() -> i64 {
    #[repr(C)]
    struct RusageBuf {
        words: [i64; 32],
    }

    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut RusageBuf) -> i32;
    }

    const RUSAGE_SELF: i32 = 0;
    let mut usage = RusageBuf { words: [0; 32] };
    let rc = unsafe { getrusage(RUSAGE_SELF, &mut usage) };
    if rc != 0 {
        return -1;
    }
    let raw = usage.words[4];
    if cfg!(target_os = "macos") {
        raw / 1024
    } else {
        raw
    }
}

#[cfg(not(all(
    target_pointer_width = "64",
    any(target_os = "macos", target_os = "linux")
)))]
fn get_peak_rss_kb() -> i64 {
    -1
}

#[cfg(all(target_pointer_width = "64", target_os = "macos"))]
fn get_current_rss_kb() -> i64 {
    #[repr(C)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: [u32; 2],
        system_time: [u32; 2],
        policy: i32,
        suspend_count: i32,
    }

    unsafe extern "C" {
        fn mach_task_self() -> u32;
        fn task_info(
            target_task: u32,
            flavor: i32,
            task_info_out: *mut MachTaskBasicInfo,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    const MACH_TASK_BASIC_INFO: i32 = 20;
    let mut info = MachTaskBasicInfo {
        virtual_size: 0,
        resident_size: 0,
        resident_size_max: 0,
        user_time: [0, 0],
        system_time: [0, 0],
        policy: 0,
        suspend_count: 0,
    };
    let mut count = (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;
    let rc = unsafe {
        task_info(
            mach_task_self(),
            MACH_TASK_BASIC_INFO,
            &mut info,
            &mut count,
        )
    };
    if rc != 0 {
        return -1;
    }
    (info.resident_size / 1024) as i64
}

#[cfg(all(target_pointer_width = "64", target_os = "linux"))]
fn get_current_rss_kb() -> i64 {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return -1;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<i64>().ok())
            {
                return kb;
            }
        }
    }
    -1
}

#[cfg(not(all(
    target_pointer_width = "64",
    any(target_os = "macos", target_os = "linux")
)))]
fn get_current_rss_kb() -> i64 {
    -1
}

// ---------------------------------------------------------------------------
// Compact binary graph reader (`SXEDGE1\0`)
// ---------------------------------------------------------------------------

fn read_u32_le<R: Read>(reader: &mut R) -> u32 {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).expect("EOF reading u32");
    u32::from_le_bytes(buf)
}

fn load_binary_graph(path: &str) -> (usize, Vec<[usize; 2]>, Vec<f64>) {
    let file = File::open(path).unwrap_or_else(|e| panic!("failed to open {path}: {e}"));
    let mut reader = BufReader::with_capacity(1 << 20, file);

    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic).expect("EOF reading magic");
    assert_eq!(&magic, BIN_MAGIC, "invalid binary magic in {path}");

    let num_nodes = read_u32_le(&mut reader) as usize;
    let num_edges = read_u32_le(&mut reader) as usize;

    let mut endpoints = Vec::with_capacity(num_edges);
    let mut ep_buf = vec![0u8; 8 * 8192];
    let mut remaining = num_edges;
    while remaining > 0 {
        let batch = remaining.min(8192);
        let bytes = &mut ep_buf[..batch * 8];
        reader.read_exact(bytes).expect("EOF reading endpoints");
        for chunk in bytes.chunks_exact(8) {
            let u = u32::from_le_bytes(chunk[0..4].try_into().unwrap()) as usize;
            let v = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) as usize;
            endpoints.push([u, v]);
        }
        remaining -= batch;
    }

    let mut costs = Vec::with_capacity(num_edges);
    let mut c_buf = vec![0u8; 8 * 8192];
    remaining = num_edges;
    while remaining > 0 {
        let batch = remaining.min(8192);
        let bytes = &mut c_buf[..batch * 8];
        reader.read_exact(bytes).expect("EOF reading costs");
        for chunk in bytes.chunks_exact(8) {
            costs.push(f64::from_le_bytes(chunk.try_into().unwrap()));
        }
        remaining -= batch;
    }

    (num_nodes, endpoints, costs)
}

// ---------------------------------------------------------------------------
// Fast edge deduplication (drops self-loops, keeps first/min cost)
// ---------------------------------------------------------------------------

fn dedup_edges(mut raw: Vec<(u64, f64)>) -> (Vec<[usize; 2]>, Vec<f64>) {
    raw.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut endpoints = Vec::with_capacity(raw.len());
    let mut costs = Vec::with_capacity(raw.len());
    let mut prev_key = u64::MAX;
    for (key, cost) in raw {
        if key == prev_key {
            continue;
        }
        prev_key = key;
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        if u != v {
            endpoints.push([u, v]);
            costs.push(cost);
        }
    }
    endpoints.shrink_to_fit();
    costs.shrink_to_fit();
    (endpoints, costs)
}

#[inline]
fn pack_undir(u: usize, v: usize) -> u64 {
    let (a, b) = if u < v { (u, v) } else { (v, u) };
    ((a as u64) << 32) | (b as u64)
}

#[inline]
fn pack_dir(u: usize, v: usize) -> u64 {
    ((u as u64) << 32) | (v as u64)
}

// ---------------------------------------------------------------------------
// Undirected biological graph generators
// ---------------------------------------------------------------------------

/// Scale-free Barabasi-Albert PPI network in O(m) time with zero sorting.
fn gen_undir_bio_ppi_scalefree(
    num_nodes: usize,
    target_m: usize,
    rng: &mut Rng,
) -> (usize, Vec<[usize; 2]>, Vec<f64>) {
    let n = num_nodes.max(16);
    let attach = (target_m / n).max(1).min(n - 2);
    let m0 = (attach + 1).max(3);
    let init_edges = m0 * (m0 - 1) / 2;
    let total_edges = init_edges + (n - m0) * attach;

    let mut endpoints = Vec::with_capacity(total_edges);
    let mut stubs: Vec<u32> = Vec::with_capacity(total_edges * 2);

    for u in 0..m0 {
        for v in (u + 1)..m0 {
            endpoints.push([u, v]);
            stubs.push(u as u32);
            stubs.push(v as u32);
        }
    }

    let mut chosen: Vec<usize> = Vec::with_capacity(attach);
    for u in m0..n {
        chosen.clear();
        while chosen.len() < attach {
            let target = stubs[rng.usize_below(stubs.len())] as usize;
            if !chosen.contains(&target) {
                chosen.push(target);
            }
        }
        for &v in &chosen {
            endpoints.push([v, u]);
            stubs.push(v as u32);
            stubs.push(u as u32);
        }
    }
    drop(stubs);

    let mut costs = Vec::with_capacity(endpoints.len());
    for _ in 0..endpoints.len() {
        costs.push(rng.uniform(0.5, 5.0));
    }
    (n, endpoints, costs)
}

/// Modular pathway clusters (hub-biased) joined by sparse expensive crosstalk bridges.
fn gen_undir_bio_modular_pathways(
    num_nodes: usize,
    target_m: usize,
    rng: &mut Rng,
) -> (usize, Vec<[usize; 2]>, Vec<f64>) {
    let n = num_nodes.max(64);
    let num_modules = (n / 128).clamp(8, 256);
    let mod_size = n / num_modules;
    let actual_n = num_modules * mod_size;
    let avg_deg = ((2 * target_m) / actual_n).max(4);
    let intra_per_node = (avg_deg / 2).max(2);

    let mut raw: Vec<(u64, f64)> = Vec::with_capacity(target_m + actual_n);
    let hub_sampler = ZipfSampler::new(mod_size, 0.75);

    for m in 0..num_modules {
        let base = m * mod_size;
        // Spanning backbone path inside module.
        for i in 0..(mod_size - 1) {
            raw.push((pack_undir(base + i, base + i + 1), rng.uniform(0.4, 2.0)));
        }
        // Hub-biased intra-module interactions.
        let extra = mod_size * intra_per_node;
        for _ in 0..extra {
            let u = base + hub_sampler.sample(rng);
            let v = base + rng.usize_below(mod_size);
            if u != v {
                raw.push((pack_undir(u, v), rng.uniform(0.5, 3.0)));
            }
        }
        // Crosstalk ring + random inter-module bridges (higher cost).
        let nxt = (m + 1) % num_modules;
        let bridges = (mod_size / 16).clamp(3, 32);
        for _ in 0..bridges {
            let u = base + hub_sampler.sample(rng);
            let v = nxt * mod_size + hub_sampler.sample(rng);
            raw.push((pack_undir(u, v), rng.uniform(3.5, 8.0)));
        }
        for _ in 0..(bridges / 2).max(2) {
            let other = rng.usize_below(num_modules);
            if other != m {
                let u = base + rng.usize_below(mod_size);
                let v = other * mod_size + rng.usize_below(mod_size);
                raw.push((pack_undir(u, v), rng.uniform(4.0, 9.0)));
            }
        }
    }

    let (endpoints, costs) = dedup_edges(raw);
    (actual_n, endpoints, costs)
}

/// Fixed-n dense STRING-like power-law hub PPI (e.g., n=20k, m up to 10M).
fn gen_undir_bio_dense_ppi(
    num_nodes: usize,
    target_m: usize,
    rng: &mut Rng,
) -> (usize, Vec<[usize; 2]>, Vec<f64>) {
    let n = num_nodes.max(64);
    let max_m = n * (n - 1) / 2;
    let m_goal = target_m.min(max_m);
    let hub = ZipfSampler::new(n, 0.55);

    // Oversample slightly so deduplication lands close to m_goal.
    let oversample = ((m_goal as f64) * 1.15) as usize + n;
    let mut raw: Vec<(u64, f64)> = Vec::with_capacity(oversample);
    // Guarantee connectivity via a cheap random spanning tree backbone.
    for v in 1..n {
        let u = rng.usize_below(v);
        raw.push((pack_undir(u, v), rng.uniform(0.3, 2.0)));
    }
    for _ in 0..oversample {
        let u = hub.sample(rng);
        let v = if rng.next_f64() < 0.5 {
            hub.sample(rng)
        } else {
            rng.usize_below(n)
        };
        if u != v {
            // STRING-like -log(score) cost profile in [0.05, 1.9].
            let score = rng.uniform(0.15, 0.99);
            raw.push((pack_undir(u, v), -score.ln()));
        }
    }
    let (mut endpoints, mut costs) = dedup_edges(raw);
    if endpoints.len() > m_goal {
        // Uniformly subsample without biasing against high-ID vertices (since `dedup_edges`
        // returns edges sorted by `(u, v)`), while keeping a connected spanning tree.
        let mut parent: Vec<usize> = (0..n).collect();
        let find = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        let mut keep_ep = Vec::with_capacity(m_goal);
        let mut keep_c = Vec::with_capacity(m_goal);
        let mut extras: Vec<usize> = Vec::with_capacity(endpoints.len());
        for (idx, &[u, v]) in endpoints.iter().enumerate() {
            let ru = find(&mut parent, u);
            let rv = find(&mut parent, v);
            if ru != rv {
                parent[ru] = rv;
                keep_ep.push([u, v]);
                keep_c.push(costs[idx]);
            } else {
                extras.push(idx);
            }
        }
        let need = m_goal.saturating_sub(keep_ep.len()).min(extras.len());
        for i in 0..need {
            let j = i + rng.usize_below(extras.len() - i);
            extras.swap(i, j);
            let idx = extras[i];
            keep_ep.push(endpoints[idx]);
            keep_c.push(costs[idx]);
        }
        endpoints = keep_ep;
        costs = keep_c;
    }
    (n, endpoints, costs)
}

// ---------------------------------------------------------------------------
// Directed biological PKN generators
// ---------------------------------------------------------------------------

struct DirectedBenchInstance {
    num_nodes: usize,
    endpoints: Vec<[usize; 2]>,
    costs: Vec<f64>,
    root_pool: Vec<usize>,
    readout_pool: Vec<usize>,
}

/// Parallel 4-layer Reactome/SIGNOR signaling cascades with crosstalk & short feedback.
fn gen_dir_bio_signaling_modules(
    num_nodes: usize,
    target_m: usize,
    rng: &mut Rng,
) -> DirectedBenchInstance {
    let n = num_nodes.max(64);
    let num_modules = (n / 128).clamp(8, 512);
    let mod_size = n / num_modules;
    let actual_n = num_modules * mod_size;
    let scale_factor = ((target_m as f64) / (actual_n as f64 * 3.5)).clamp(1.0, 20.0);
    let k_in_base = (3.0 * scale_factor).round() as usize;

    let mut raw: Vec<(u64, f64)> = Vec::with_capacity(target_m + actual_n);
    let mut root_pool = Vec::new();
    let mut readout_pool = Vec::new();
    let mut mod_l1: Vec<(usize, usize)> = Vec::with_capacity(num_modules);

    for m in 0..num_modules {
        let base = m * mod_size;
        let l0 = ((0.10 * mod_size as f64).round() as usize).max(1);
        let l1 = ((0.25 * mod_size as f64).round() as usize).max(2);
        let l2 = ((0.30 * mod_size as f64).round() as usize).max(2);
        let l3 = mod_size.saturating_sub(l0 + l1 + l2).max(2);
        let c0 = base;
        let c1 = base + l0;
        let c2 = c1 + l1;
        let c3 = c2 + l2;
        let c4 = (c3 + l3).min(base + mod_size);

        for u in c0..c1 {
            root_pool.push(u);
        }
        for u in c3..c4 {
            readout_pool.push(u);
        }
        mod_l1.push((c1, c2));

        let layers = [(c0, c1), (c1, c2), (c2, c3), (c3, c4)];
        for li in 0..3 {
            let (s0, s1) = layers[li];
            let (d0, d1) = layers[li + 1];
            let slen = s1 - s0;
            if slen == 0 || d1 <= d0 {
                continue;
            }
            let hub = ZipfSampler::new(slen, 0.7);
            let k_in = k_in_base.min(slen).max(2);
            if li == 0 {
                for v in d0..d1 {
                    raw.push((pack_dir(s0, v), rng.uniform(0.5, 2.0)));
                }
            }
            for v in d0..d1 {
                for _ in 0..k_in {
                    let u = s0 + hub.sample(rng);
                    raw.push((pack_dir(u, v), rng.uniform(0.4, 2.5)));
                }
            }
        }

        // Skip-layer feed-forward (l1 -> l3) and short feedback (l2 -> l1).
        let n_skip = ((c4 - c3) / 2).max(1);
        for _ in 0..n_skip {
            let u = c1 + rng.usize_below((c2 - c1).max(1));
            let v = c3 + rng.usize_below((c4 - c3).max(1));
            raw.push((pack_dir(u, v), rng.uniform(1.0, 3.5)));
        }
        let n_fb = ((c3 - c2) / 3).max(1);
        for _ in 0..n_fb {
            let u = c2 + rng.usize_below((c3 - c2).max(1));
            let v = c1 + rng.usize_below((c2 - c1).max(1));
            raw.push((pack_dir(u, v), rng.uniform(0.8, 3.0)));
        }
    }

    // Sparse inter-module crosstalk bridges (higher cost).
    for m in 0..num_modules {
        let (s0, s1) = mod_l1[m];
        let slen = (s1 - s0).max(1);
        let targets = [(m + 1) % num_modules, rng.usize_below(num_modules)];
        let n_x = (mod_size / 12).clamp(2, 16);
        for &tm in &targets {
            if tm == m {
                continue;
            }
            let (d0, d1) = mod_l1[tm];
            let dlen = (d1 - d0).max(1);
            for _ in 0..n_x {
                let u = s0 + rng.usize_below(slen);
                let v = d0 + rng.usize_below(dlen);
                raw.push((pack_dir(u, v), rng.uniform(2.0, 6.0)));
            }
        }
    }

    let (endpoints, costs) = dedup_edges(raw);
    DirectedBenchInstance {
        num_nodes: actual_n,
        endpoints,
        costs,
        root_pool,
        readout_pool,
    }
}

/// OmniPath + CollecTRI bowtie PKN (receptors -> cyclic kinase core SCC -> TFs -> leaf targets).
fn gen_dir_bio_bowtie_pkn(
    num_nodes: usize,
    target_m: usize,
    rng: &mut Rng,
) -> DirectedBenchInstance {
    let n = num_nodes.max(64);
    let n_rec = ((0.08 * n as f64).round() as usize).max(4);
    let n_core = ((0.27 * n as f64).round() as usize).max(10);
    let n_tf = ((0.10 * n as f64).round() as usize).max(4);
    let n_tgt = n - (n_rec + n_core + n_tf);

    let core_start = n_rec;
    let tf_start = core_start + n_core;
    let tgt_start = tf_start + n_tf;

    let core_hub = ZipfSampler::new(n_core, 0.85);
    let tf_hub = ZipfSampler::new(n_tf, 0.90);
    let mult = ((target_m as f64) / (n as f64 * 4.2)).clamp(1.0, 20.0);

    let mut raw: Vec<(u64, f64)> = Vec::with_capacity(target_m + n);

    // 1. Receptors -> Core.
    let rec_out = (4.0 * mult).round() as usize;
    for r in 0..n_rec {
        for _ in 0..rec_out {
            let v = core_start + core_hub.sample(rng);
            raw.push((pack_dir(r, v), rng.uniform(0.5, 3.0)));
        }
    }

    // 2. Cyclic signaling core (ring backbone + hub-biased signaling + 15% bidirectional PPI).
    for i in 0..n_core {
        let u = core_start + i;
        let v = core_start + ((i + 1) % n_core);
        raw.push((pack_dir(u, v), rng.uniform(0.6, 3.5)));
    }
    let n_core_arcs = ((5.0 * mult) * n_core as f64).round() as usize;
    let bidir_k = (0.15 * n_core_arcs as f64) as usize;
    for i in 0..n_core_arcs {
        let u = core_start + core_hub.sample(rng);
        let v = core_start + core_hub.sample(rng);
        if u != v {
            raw.push((pack_dir(u, v), rng.uniform(0.4, 2.5)));
            if i < bidir_k {
                raw.push((pack_dir(v, u), rng.uniform(0.4, 2.5)));
            }
        }
    }

    // 3. Core -> TFs + modest TF-TF cross-talk.
    let tf_in = (5.0 * mult).round() as usize;
    for t in tf_start..(tf_start + n_tf) {
        for _ in 0..tf_in {
            let u = core_start + core_hub.sample(rng);
            raw.push((pack_dir(u, t), rng.uniform(0.5, 3.0)));
        }
    }
    let n_tf_cross = (2.0 * mult * n_tf as f64).round() as usize;
    for _ in 0..n_tf_cross {
        let u = tf_start + tf_hub.sample(rng);
        let v = tf_start + rng.usize_below(n_tf);
        if u != v {
            raw.push((pack_dir(u, v), rng.uniform(0.6, 3.2)));
        }
    }

    // 4. TFs -> Target Genes (scale-free regulon fan-out).
    for tgt in tgt_start..n {
        let u = tf_start + tf_hub.sample(rng);
        raw.push((pack_dir(u, tgt), rng.uniform(0.4, 2.5)));
    }
    let extra_reg = ((2.0 * mult) * n_tgt as f64).round() as usize;
    for _ in 0..extra_reg {
        let u = tf_start + tf_hub.sample(rng);
        let v = tgt_start + rng.usize_below(n_tgt);
        raw.push((pack_dir(u, v), rng.uniform(0.5, 3.2)));
    }

    // 5. ~4% weak autocrine feedback targets -> core.
    let n_auto = ((0.04 * n_tgt as f64) as usize).max(1);
    for _ in 0..n_auto {
        let u = tgt_start + rng.usize_below(n_tgt);
        let v = core_start + core_hub.sample(rng);
        raw.push((pack_dir(u, v), rng.uniform(1.5, 5.0)));
    }

    let (endpoints, costs) = dedup_edges(raw);
    DirectedBenchInstance {
        num_nodes: n,
        endpoints,
        costs,
        root_pool: (0..n_rec).collect(),
        readout_pool: (tf_start..n).collect(),
    }
}

/// STRING bidirectional PPI backbone + directed kinase/TF regulatory overlay (giant SCC stress test).
fn gen_dir_bio_hybrid_ppi_grn(
    num_nodes: usize,
    target_m: usize,
    rng: &mut Rng,
) -> DirectedBenchInstance {
    let n = num_nodes.max(64);
    let ppi_undir_m = (target_m / 4).max(2 * n);
    let (_, ppi_edges, _) = gen_undir_bio_ppi_scalefree(n, ppi_undir_m, rng);

    let mut raw: Vec<(u64, f64)> = Vec::with_capacity(ppi_edges.len() * 2 + target_m / 2);
    for &[u, v] in &ppi_edges {
        raw.push((pack_dir(u, v), rng.uniform(0.5, 3.2)));
        raw.push((pack_dir(v, u), rng.uniform(0.5, 3.2)));
    }
    drop(ppi_edges);

    let n_reg = target_m.saturating_sub(raw.len()).max(3 * n);
    let hub = ZipfSampler::new(n, 0.85);
    for _ in 0..n_reg {
        let mut u = hub.sample(rng);
        let mut v = rng.usize_below(n);
        if u == v {
            continue;
        }
        if rng.next_f64() < 0.75 && u > v {
            std::mem::swap(&mut u, &mut v);
        }
        raw.push((pack_dir(u, v), rng.uniform(0.4, 2.5)));
    }

    let (endpoints, costs) = dedup_edges(raw);
    let n_up = ((0.15 * n as f64).round() as usize).max(4);
    let n_mid = ((0.25 * n as f64).round() as usize).max(6);
    DirectedBenchInstance {
        num_nodes: n,
        endpoints,
        costs,
        root_pool: (0..n_up).collect(),
        readout_pool: ((n_up + n_mid)..n).collect(),
    }
}

// ---------------------------------------------------------------------------
// Fast temporary CSR + BFS for selecting reachable directed queries
// ---------------------------------------------------------------------------

fn bfs_reachable_from_edges(
    num_nodes: usize,
    endpoints: &[[usize; 2]],
    start: usize,
) -> Vec<usize> {
    let mut offsets = vec![0u32; num_nodes + 1];
    for &[u, _] in endpoints {
        offsets[u + 1] += 1;
    }
    for i in 1..=num_nodes {
        offsets[i] += offsets[i - 1];
    }
    let mut nbrs = vec![0u32; endpoints.len()];
    let mut cur = offsets[..num_nodes].to_vec();
    for &[u, v] in endpoints {
        let slot = cur[u] as usize;
        nbrs[slot] = v as u32;
        cur[u] += 1;
    }
    drop(cur);

    let mut seen = vec![false; num_nodes];
    let mut queue = VecDeque::new();
    let mut order = Vec::new();
    seen[start] = true;
    queue.push_back(start);
    order.push(start);
    while let Some(u) = queue.pop_front() {
        let s = offsets[u] as usize;
        let e = offsets[u + 1] as usize;
        for &w in &nbrs[s..e] {
            let wi = w as usize;
            if !seen[wi] {
                seen[wi] = true;
                order.push(wi);
                queue.push_back(wi);
            }
        }
    }
    order
}

fn pick_good_root_and_readouts(
    num_nodes: usize,
    endpoints: &[[usize; 2]],
    root_pool: &[usize],
    readout_pool: &[usize],
    rng: &mut Rng,
) -> (usize, Vec<usize>, Vec<usize>) {
    let sample = rng.choose_distinct(root_pool, 6.min(root_pool.len()));
    let mut best_root = sample[0];
    let mut best_reach = Vec::new();
    for &r in &sample {
        let reach = bfs_reachable_from_edges(num_nodes, endpoints, r);
        if reach.len() > best_reach.len() {
            best_root = r;
            best_reach = reach;
        }
        // Early stop if we already reach > 35% of the graph.
        if best_reach.len() * 3 >= num_nodes {
            break;
        }
    }
    let mut is_readout = vec![false; num_nodes];
    for &v in readout_pool {
        is_readout[v] = true;
    }
    let mut reachable_readouts: Vec<usize> = best_reach
        .iter()
        .copied()
        .filter(|&v| v != best_root && is_readout[v])
        .collect();
    if reachable_readouts.len() < 16 {
        reachable_readouts = best_reach
            .iter()
            .copied()
            .filter(|&v| v != best_root)
            .collect();
    }
    (best_root, best_reach, reachable_readouts)
}

// ---------------------------------------------------------------------------
// Prize & terminal generation across biological regimes
// ---------------------------------------------------------------------------

enum QueryPayload {
    SparsePrizes(Vec<(usize, f64)>),
    DensePrizes(Vec<f64>),
    Mandatory(Vec<usize>),
}

fn largest_connected_component(num_nodes: usize, endpoints: &[[usize; 2]]) -> Vec<usize> {
    let mut offsets = vec![0u32; num_nodes + 1];
    for &[u, v] in endpoints {
        if u != v {
            offsets[u + 1] += 1;
            offsets[v + 1] += 1;
        }
    }
    for i in 1..=num_nodes {
        offsets[i] += offsets[i - 1];
    }
    let mut nbrs = vec![0u32; offsets[num_nodes] as usize];
    let mut cur = offsets[..num_nodes].to_vec();
    for &[u, v] in endpoints {
        if u != v {
            nbrs[cur[u] as usize] = v as u32;
            cur[u] += 1;
            nbrs[cur[v] as usize] = u as u32;
            cur[v] += 1;
        }
    }
    drop(cur);

    let mut seen = vec![false; num_nodes];
    let mut best: Vec<usize> = Vec::new();
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    for start in 0..num_nodes {
        if seen[start] || offsets[start] == offsets[start + 1] {
            continue;
        }
        comp.clear();
        seen[start] = true;
        queue.push_back(start);
        comp.push(start);
        while let Some(u) = queue.pop_front() {
            let s = offsets[u] as usize;
            let e = offsets[u + 1] as usize;
            for &w in &nbrs[s..e] {
                let wi = w as usize;
                if !seen[wi] {
                    seen[wi] = true;
                    queue.push_back(wi);
                    comp.push(wi);
                }
            }
        }
        if comp.len() > best.len() {
            best = comp.clone();
        }
    }
    if best.is_empty() {
        (0..num_nodes).collect()
    } else {
        best
    }
}

fn generate_undir_query(
    num_nodes: usize,
    lcc: &[usize],
    regime: &str,
    mean_edge_cost: f64,
    rng: &mut Rng,
) -> QueryPayload {
    match regime {
        "sparse_20" => {
            let chosen = rng.choose_distinct_range(num_nodes, 20.min(num_nodes));
            let prizes = chosen
                .into_iter()
                .map(|v| {
                    let p = rng.lognormal_clipped(0.8, 0.75, 0.3, 20.0) * mean_edge_cost;
                    (v, p)
                })
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "omics_500" => {
            let k = 500.min(num_nodes / 4).max(10);
            let chosen = rng.choose_distinct_range(num_nodes, k);
            let prizes = chosen
                .into_iter()
                .map(|v| {
                    let p = rng.lognormal_clipped(0.6, 0.85, 0.2, 18.0) * mean_edge_cost;
                    (v, p)
                })
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "omics_2pct" => {
            let k = (num_nodes / 50).clamp(50, 5_000).min(num_nodes);
            let chosen = rng.choose_distinct_range(num_nodes, k);
            let prizes = chosen
                .into_iter()
                .map(|v| {
                    let p = rng.lognormal_clipped(0.5, 0.85, 0.15, 16.0) * mean_edge_cost;
                    (v, p)
                })
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "beta_low" => {
            let k = 500.min(num_nodes / 4).max(10);
            let chosen = rng.choose_distinct_range(num_nodes, k);
            let prizes = chosen
                .into_iter()
                .map(|v| (v, rng.uniform(0.15, 0.65) * mean_edge_cost))
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "beta_mid" => {
            let k = 500.min(num_nodes / 4).max(10);
            let chosen = rng.choose_distinct_range(num_nodes, k);
            let prizes = chosen
                .into_iter()
                .map(|v| (v, rng.uniform(0.7, 2.2) * mean_edge_cost))
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "beta_high" => {
            let k = 500.min(num_nodes / 4).max(10);
            let chosen = rng.choose_distinct_range(num_nodes, k);
            let prizes = chosen
                .into_iter()
                .map(|v| (v, rng.uniform(4.0, 12.0) * mean_edge_cost))
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "dense_25pct" => {
            let mut prizes = vec![0.0; num_nodes];
            for p in &mut prizes {
                if rng.next_f64() < 0.25 {
                    *p = rng.lognormal_clipped(0.2, 0.8, 0.1, 10.0) * mean_edge_cost;
                }
            }
            QueryPayload::DensePrizes(prizes)
        }
        "dense_100pct" => {
            let mut prizes = Vec::with_capacity(num_nodes);
            for _ in 0..num_nodes {
                // Calibrated near critical edge cost so strong pruning works hard.
                prizes.push(rng.uniform(0.2, 1.8) * mean_edge_cost);
            }
            QueryPayload::DensePrizes(prizes)
        }
        "mandatory_20" => {
            let terms = rng.choose_distinct(lcc, 20.min(lcc.len()));
            QueryPayload::Mandatory(terms)
        }
        "mandatory_200" => {
            let terms = rng.choose_distinct(lcc, 200.min(lcc.len()));
            QueryPayload::Mandatory(terms)
        }
        other => panic!("unknown regime: {other}"),
    }
}

fn generate_dir_query(
    topology: &str,
    reachable_readouts: &[usize],
    regime: &str,
    mean_arc_cost: f64,
    rng: &mut Rng,
) -> QueryPayload {
    let pool_len = reachable_readouts.len();
    let pick_readouts = |k: usize, rng: &mut Rng| -> Vec<usize> {
        let k = k.min(pool_len);
        if topology == "bio_signaling_modules" && pool_len > k * 2 {
            // `reachable_readouts` is in BFS order from `root`: cluster 70% in the
            // root's active pathway neighborhood and 30% as distant module decoys.
            let near_end = (k * 3).max(200).min(pool_len);
            let k_near = ((0.7 * k as f64).round() as usize).min(near_end);
            let k_far = k.saturating_sub(k_near).min(pool_len - near_end);
            let mut out = rng.choose_distinct(&reachable_readouts[..near_end], k_near);
            out.extend(rng.choose_distinct(&reachable_readouts[near_end..], k_far));
            out
        } else {
            rng.choose_distinct(reachable_readouts, k)
        }
    };
    match regime {
        "sparse_20" => {
            let chosen = pick_readouts(20, rng);
            let prizes = chosen
                .into_iter()
                .map(|v| {
                    let p = rng.lognormal_clipped(0.9, 0.7, 0.3, 18.0) * mean_arc_cost;
                    (v, p)
                })
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "omics_200" => {
            let chosen = pick_readouts(200, rng);
            let prizes = chosen
                .into_iter()
                .map(|v| {
                    let p = rng.lognormal_clipped(0.7, 0.8, 0.2, 16.0) * mean_arc_cost;
                    (v, p)
                })
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "omics_500" => {
            let chosen = pick_readouts(500, rng);
            let prizes = chosen
                .into_iter()
                .map(|v| {
                    let p = rng.lognormal_clipped(0.6, 0.85, 0.2, 15.0) * mean_arc_cost;
                    (v, p)
                })
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "beta_low" => {
            let chosen = pick_readouts(100, rng);
            let prizes = chosen
                .into_iter()
                .map(|v| (v, rng.uniform(0.2, 0.7) * mean_arc_cost))
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "beta_mid" => {
            let chosen = pick_readouts(100, rng);
            let prizes = chosen
                .into_iter()
                .map(|v| (v, rng.uniform(0.9, 2.8) * mean_arc_cost))
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "beta_high" => {
            let chosen = pick_readouts(100, rng);
            let prizes = chosen
                .into_iter()
                .map(|v| (v, rng.uniform(5.0, 15.0) * mean_arc_cost))
                .collect();
            QueryPayload::SparsePrizes(prizes)
        }
        "mandatory_20" => {
            let terms = pick_readouts(20, rng);
            QueryPayload::Mandatory(terms)
        }
        "mandatory_100" => {
            let terms = pick_readouts(100, rng);
            QueryPayload::Mandatory(terms)
        }
        other => panic!("unknown directed regime: {other}"),
    }
}

// ---------------------------------------------------------------------------
// Planted-pathway ground-truth benchmark (provable OPT & noisy hard variants)
// ---------------------------------------------------------------------------

struct PlantedSpec {
    root: usize,
    planted_nodes: HashSet<usize>,
    planted_edges: HashSet<(usize, usize)>,
    planted_obj: f64,
    prizes: Vec<(usize, f64)>,
}

/// Plants a 40-node branching signaling tree inside an undirected or directed graph.
///
/// In `exact = true` mode:
/// - Every planted edge has cost in `[0.05, 0.10]` (total tree cost <= 3.9).
/// - Every background edge is scaled to `>= 4.5` (strictly greater than the entire planted tree!).
/// - Every decoy prize is in `[0.1, 0.8]` (`<< 4.5`) and every planted leaf prize is in `[6.0, 10.0]` (`> 3.9`).
///
/// This mathematically guarantees that the planted tree is the **unique global optimum**
/// even on a 10M-edge graph!
///
/// In `exact = false` ("hard") mode:
/// - Background edges keep their natural generator costs (e.g., `[0.4, 5.0]`) and planted
///   edges cost `[0.15, 0.45]`, testing recovery F1 and objective ratio against a
///   non-trivially embedded pathway.
fn plant_signaling_tree(
    num_nodes: usize,
    endpoints: &mut Vec<[usize; 2]>,
    costs: &mut Vec<f64>,
    directed: bool,
    exact_mode: bool,
    rng: &mut Rng,
) -> PlantedSpec {
    let k_tree = 40usize.min(num_nodes);
    let mut tree_nodes = Vec::with_capacity(k_tree);
    let mut seen = HashSet::with_capacity(k_tree * 2);
    // Pick root = 0 (upstream receptor on bowtie) and 39 distinct interior/leaf nodes.
    tree_nodes.push(0);
    seen.insert(0);
    while tree_nodes.len() < k_tree {
        let v = rng.usize_below(num_nodes);
        if seen.insert(v) {
            tree_nodes.push(v);
        }
    }

    if exact_mode {
        for c in costs.iter_mut() {
            if *c < 4.5 {
                *c += 4.5;
            }
        }
    }

    let mut planted_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut has_child = vec![false; k_tree];
    let mut tree_edge_cost = 0.0;

    // Build a 4-tier branching signaling tree over tree_nodes[0..k_tree].
    for i in 1..k_tree {
        // Attach to an earlier node with branching factor ~2-3.
        let parent_idx = (i - 1) / 3;
        has_child[parent_idx] = true;
        let u = tree_nodes[parent_idx];
        let v = tree_nodes[i];
        let c = if exact_mode {
            rng.uniform(0.05, 0.10)
        } else {
            rng.uniform(0.15, 0.45)
        };
        endpoints.push([u, v]);
        costs.push(c);
        tree_edge_cost += c;
        let key = if directed {
            (u, v)
        } else {
            (u.min(v), u.max(v))
        };
        planted_edges.insert(key);
    }

    let mut prizes = Vec::new();
    for (idx, &v) in tree_nodes.iter().enumerate() {
        if !has_child[idx] {
            let p = if exact_mode {
                rng.uniform(6.0, 10.0)
            } else {
                rng.uniform(3.0, 7.0)
            };
            prizes.push((v, p));
        }
    }

    // Add 1,000 decoy prizes on background nodes.
    let n_decoys = 1_000.min(num_nodes.saturating_sub(k_tree));
    let mut decoy_sum = 0.0;
    let mut decoy_seen = HashSet::with_capacity(n_decoys * 2);
    while decoy_seen.len() < n_decoys {
        let v = rng.usize_below(num_nodes);
        if !seen.contains(&v) && decoy_seen.insert(v) {
            let p = if exact_mode {
                rng.uniform(0.1, 0.8)
            } else {
                rng.uniform(0.1, 0.6)
            };
            prizes.push((v, p));
            decoy_sum += p;
        }
    }

    PlantedSpec {
        root: tree_nodes[0],
        planted_nodes: seen,
        planted_edges,
        planted_obj: tree_edge_cost + decoy_sum,
        prizes,
    }
}

fn compute_f1<T: Eq + std::hash::Hash>(truth: &HashSet<T>, pred: &HashSet<T>) -> f64 {
    if truth.is_empty() && pred.is_empty() {
        return 1.0;
    }
    let tp = truth.intersection(pred).count() as f64;
    let denom = (truth.len() + pred.len()) as f64;
    if denom == 0.0 { 0.0 } else { 2.0 * tp / denom }
}

// ---------------------------------------------------------------------------
// Helpers & CLI parsing
// ---------------------------------------------------------------------------

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

struct Cli {
    kind: String,
    topology: String,
    n: usize,
    m: usize,
    regime: String,
    root_mode: String,
    pruning: Pruning,
    extractor: Extractor,
    queries: usize,
    seed: u64,
    bin_path: Option<String>,
    planted_exact: bool,
}

fn parse_cli() -> Cli {
    let args: Vec<String> = env::args().collect();
    let mut cli = Cli {
        kind: "undirected".to_string(),
        topology: "bio_ppi_scalefree".to_string(),
        n: 100_000,
        m: 500_000,
        regime: "omics_500".to_string(),
        root_mode: "fixed".to_string(),
        pruning: Pruning::Strong,
        extractor: Extractor::ReverseSph,
        queries: 3,
        seed: 42,
        bin_path: None,
        planted_exact: true,
    };

    let next_val = |args: &[String], idx: &mut usize, flag: &str| -> String {
        *idx += 1;
        assert!(*idx < args.len(), "missing value after {flag}");
        let v = args[*idx].clone();
        *idx += 1;
        v
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" => i += 1,
            "--kind" => cli.kind = next_val(&args, &mut i, "--kind"),
            "--topology" => cli.topology = next_val(&args, &mut i, "--topology"),
            "--n" => cli.n = next_val(&args, &mut i, "--n").parse().expect("invalid --n"),
            "--m" => cli.m = next_val(&args, &mut i, "--m").parse().expect("invalid --m"),
            "--regime" => cli.regime = next_val(&args, &mut i, "--regime"),
            "--root-mode" => cli.root_mode = next_val(&args, &mut i, "--root-mode"),
            "--pruning" => {
                let v = next_val(&args, &mut i, "--pruning");
                cli.pruning = match v.as_str() {
                    "strong" => Pruning::Strong,
                    "gw" => Pruning::Gw,
                    other => panic!("unknown --pruning {other}"),
                };
            }
            "--extractor" => {
                let v = next_val(&args, &mut i, "--extractor");
                cli.extractor = match v.as_str() {
                    "reverse_sph" => Extractor::ReverseSph,
                    "best" => Extractor::Best,
                    "edmonds" => Extractor::Edmonds,
                    "shortest_path" => Extractor::ShortestPath,
                    other => panic!("unknown --extractor {other}"),
                };
            }
            "--queries" => {
                cli.queries = next_val(&args, &mut i, "--queries")
                    .parse()
                    .expect("invalid --queries");
            }
            "--seed" => {
                cli.seed = next_val(&args, &mut i, "--seed")
                    .parse()
                    .expect("invalid --seed");
            }
            "--bin" => cli.bin_path = Some(next_val(&args, &mut i, "--bin")),
            "--planted-mode" => {
                let v = next_val(&args, &mut i, "--planted-mode");
                cli.planted_exact = match v.as_str() {
                    "exact" => true,
                    "hard" => false,
                    other => panic!("unknown --planted-mode {other}"),
                };
            }
            other => panic!("unknown flag: {other}"),
        }
    }
    cli
}

// ---------------------------------------------------------------------------
// Runners
// ---------------------------------------------------------------------------

fn run_undirected(cli: &Cli) {
    let mut rng = Rng::new(cli.seed);
    let t_gen = Instant::now();
    let (n, endpoints, costs) = if let Some(ref path) = cli.bin_path {
        load_binary_graph(path)
    } else {
        match cli.topology.as_str() {
            "bio_ppi_scalefree" => gen_undir_bio_ppi_scalefree(cli.n, cli.m, &mut rng),
            "bio_modular_pathways" => gen_undir_bio_modular_pathways(cli.n, cli.m, &mut rng),
            "bio_dense_ppi" => gen_undir_bio_dense_ppi(cli.n, cli.m, &mut rng),
            other => panic!("unknown undirected topology: {other}"),
        }
    };
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;
    let m = endpoints.len();
    let mean_cost = if m > 0 {
        costs.iter().sum::<f64>() / (m as f64)
    } else {
        1.0
    };

    let lcc = if cli.regime.starts_with("mandatory_") {
        largest_connected_component(n, &endpoints)
    } else {
        Vec::new()
    };

    let t_build = Instant::now();
    let graph = Arc::new(Graph::new(n, endpoints, costs).expect("Graph::new failed"));
    let mut solver = Solver::new(Arc::clone(&graph));
    // Materialize the lazy CSR incidence index without O(n) export: using a target
    // distinct from source `0` with `cutoff = Some(0.0)` forces `for_each_incident(0)`.
    let dummy_target = usize::from(n > 1);
    let _ = solver
        .multi_source_distances(&[0], Some(&[dummy_target]), Some(0.0))
        .expect("CSR warmup failed");
    let graph_build_ms = t_build.elapsed().as_secs_f64() * 1e3;
    let rss_after_graph_mb = (get_current_rss_kb() as f64) / 1024.0;

    let num_q = cli.queries.max(1);

    let mut times_ms = Vec::with_capacity(num_q);
    let mut last_sel_nodes = 0usize;
    let mut last_sel_edges = 0usize;
    let mut last_obj = 0.0f64;
    let mut last_num_prized = 0usize;
    let mut last_collected_pct = 0.0f64;
    let mut cold_ms = 0.0f64;

    let root_mode_label = if cli.root_mode == "rooted" {
        "rooted"
    } else {
        "unrooted"
    };
    let required_node = if root_mode_label == "rooted" {
        Some(0usize)
    } else {
        None
    };

    for qi in 0..num_q {
        let q = generate_undir_query(n, &lcc, &cli.regime, mean_cost, &mut rng);
        let t0 = Instant::now();
        let sol = match &q {
            QueryPayload::SparsePrizes(sp) => {
                last_num_prized = sp.len();
                solver
                    .prize_collecting_tree_sparse(sp, required_node, cli.pruning)
                    .expect("PCST sparse solve failed")
            }
            QueryPayload::DensePrizes(dp) => {
                last_num_prized = dp.iter().filter(|&&p| p > 0.0).count();
                solver
                    .prize_collecting_tree(dp, required_node, cli.pruning)
                    .expect("PCST dense solve failed")
            }
            QueryPayload::Mandatory(terms) => {
                last_num_prized = terms.len();
                solver
                    .steiner_tree(terms)
                    .expect("Mehlhorn steiner_tree failed")
            }
        };
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        black_box(sol.objective());
        if qi == 0 {
            cold_ms = dt;
        }
        times_ms.push(dt);
        last_sel_nodes = sol.node_indices().len();
        last_sel_edges = sol.edge_indices().len();
        last_obj = sol.objective();

        if let QueryPayload::SparsePrizes(sp) = &q {
            let sel: HashSet<usize> = sol.node_indices().iter().copied().collect();
            let got = sp.iter().filter(|(v, _)| sel.contains(v)).count();
            last_collected_pct = 100.0 * (got as f64) / (sp.len().max(1) as f64);
        } else if let QueryPayload::DensePrizes(dp) = &q {
            let got = sol.node_indices().iter().filter(|&&v| dp[v] > 0.0).count();
            last_collected_pct = 100.0 * (got as f64) / (last_num_prized.max(1) as f64);
        } else {
            last_collected_pct = 100.0;
        }
    }

    let rss_after_solve_mb = (get_current_rss_kb() as f64) / 1024.0;
    let peak_rss_mb = (get_peak_rss_kb() as f64) / 1024.0;
    let mut warm_slice = if times_ms.len() > 1 {
        times_ms[1..].to_vec()
    } else {
        times_ms.clone()
    };
    let warm_med_ms = median_f64(&mut warm_slice);
    let warm_max_ms = warm_slice.iter().copied().fold(0.0f64, f64::max);
    let bpe_graph = if m > 0 {
        (rss_after_graph_mb * 1024.0 * 1024.0) / (m as f64)
    } else {
        0.0
    };
    let bpe_peak = if m > 0 {
        (peak_rss_mb * 1024.0 * 1024.0) / (m as f64)
    } else {
        0.0
    };

    println!(
        "{{\"kind\":\"undirected\",\"topology\":\"{}\",\"n\":{},\"m\":{},\"avg_deg\":{:.2},\
         \"regime\":\"{}\",\"root_mode\":\"{}\",\"queries\":{},\
         \"gen_ms\":{:.2},\"graph_build_ms\":{:.2},\"cold_ms\":{:.3},\
         \"warm_median_ms\":{:.3},\"warm_max_ms\":{:.3},\
         \"rss_graph_mb\":{:.2},\"rss_solve_mb\":{:.2},\"peak_rss_mb\":{:.2},\
         \"bytes_per_edge_graph\":{:.1},\"bytes_per_edge_peak\":{:.1},\
         \"num_prized\":{},\"selected_nodes\":{},\"selected_edges\":{},\
         \"prizes_collected_pct\":{:.1},\"objective\":{:.6}}}",
        cli.topology,
        n,
        m,
        (2.0 * m as f64) / (n.max(1) as f64),
        cli.regime,
        root_mode_label,
        num_q,
        gen_ms,
        graph_build_ms,
        cold_ms,
        warm_med_ms,
        warm_max_ms,
        rss_after_graph_mb,
        rss_after_solve_mb,
        peak_rss_mb,
        bpe_graph,
        bpe_peak,
        last_num_prized,
        last_sel_nodes,
        last_sel_edges,
        last_collected_pct,
        last_obj
    );
}

fn run_directed(cli: &Cli) {
    let mut rng = Rng::new(cli.seed);
    let t_gen = Instant::now();
    let inst = if let Some(ref path) = cli.bin_path {
        let (n, endpoints, costs) = load_binary_graph(path);
        DirectedBenchInstance {
            num_nodes: n,
            endpoints,
            costs,
            root_pool: (0..n.min(200)).collect(),
            readout_pool: (0..n).collect(),
        }
    } else {
        match cli.topology.as_str() {
            "bio_signaling_modules" => gen_dir_bio_signaling_modules(cli.n, cli.m, &mut rng),
            "bio_bowtie_pkn" => gen_dir_bio_bowtie_pkn(cli.n, cli.m, &mut rng),
            "bio_hybrid_ppi_grn" => gen_dir_bio_hybrid_ppi_grn(cli.n, cli.m, &mut rng),
            other => panic!("unknown directed topology: {other}"),
        }
    };
    let n = inst.num_nodes;
    let m = inst.endpoints.len();
    let mean_cost = if m > 0 {
        inst.costs.iter().sum::<f64>() / (m as f64)
    } else {
        1.0
    };

    let (root, reach, reachable_readouts) = pick_good_root_and_readouts(
        n,
        &inst.endpoints,
        &inst.root_pool,
        &inst.readout_pool,
        &mut rng,
    );
    let mut cand_roots = vec![root];
    let others: Vec<usize> = inst
        .root_pool
        .iter()
        .copied()
        .filter(|&r| r != root)
        .collect();
    cand_roots.extend(rng.choose_distinct(&others, 7.min(others.len())));
    cand_roots.sort_unstable();

    let num_q = cli.queries.max(1);
    let queries: Vec<QueryPayload> = (0..num_q)
        .map(|_| {
            generate_dir_query(
                &cli.topology,
                &reachable_readouts,
                &cli.regime,
                mean_cost,
                &mut rng,
            )
        })
        .collect();
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;

    let t_build = Instant::now();
    let dg = Arc::new(DiGraph::new(n, inst.endpoints, inst.costs).expect("DiGraph::new failed"));
    // Materialize both forward (`out`) and reverse (`in`) lazy CSR tables as part of graph prep.
    black_box(dg.out_degree(root));
    black_box(dg.in_degree(root));
    let mut solver = DiSolver::new(Arc::clone(&dg))
        .with_extractor(cli.extractor)
        .with_top_k_roots(Some(16));
    let graph_build_ms = t_build.elapsed().as_secs_f64() * 1e3;
    let rss_after_graph_mb = (get_current_rss_kb() as f64) / 1024.0;

    let mut times_ms = Vec::with_capacity(num_q);
    let mut dual_gaps_lb = Vec::new();
    let mut dual_gaps_ub = Vec::new();
    let mut cold_ms = 0.0f64;
    let mut last_sel_nodes = 0usize;
    let mut last_sel_edges = 0usize;
    let mut last_obj = 0.0f64;
    let mut last_lb: Option<f64> = None;
    let mut last_num_prized = 0usize;

    for (qi, q) in queries.iter().enumerate() {
        let root_spec = match cli.root_mode.as_str() {
            "fixed" => RootSpec::Fixed(root),
            "cand8" => RootSpec::Candidates(cand_roots.clone()),
            "any16" => RootSpec::Any,
            other => panic!("unknown --root-mode {other}"),
        };
        let t0 = Instant::now();
        let sol = match q {
            QueryPayload::SparsePrizes(sp) => {
                last_num_prized = sp.len();
                solver
                    .prize_collecting_arborescence_sparse(sp, &[], root_spec, Orientation::Out)
                    .expect("DPCST sparse solve failed")
            }
            QueryPayload::DensePrizes(dp) => {
                last_num_prized = dp.iter().filter(|&&p| p > 0.0).count();
                solver
                    .prize_collecting_arborescence(dp, &[], root_spec, Orientation::Out)
                    .expect("DPCST dense solve failed")
            }
            QueryPayload::Mandatory(terms) => {
                last_num_prized = terms.len();
                solver
                    .steiner_arborescence(terms, root_spec, Orientation::Out)
                    .expect("DST solve failed")
            }
        };
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        black_box(sol.objective());
        if qi == 0 {
            cold_ms = dt;
        }
        times_ms.push(dt);
        last_sel_nodes = sol.node_indices().len();
        last_sel_edges = sol.edge_indices().len();
        last_obj = sol.objective();
        last_lb = sol.dual_bound();
        if let Some(lb) = sol.dual_bound() {
            let diff = (last_obj - lb).max(0.0);
            if lb > 1e-9 {
                dual_gaps_lb.push(100.0 * diff / lb);
            } else {
                dual_gaps_lb.push(0.0);
            }
            if last_obj > 1e-9 {
                dual_gaps_ub.push(100.0 * diff / last_obj);
            } else {
                dual_gaps_ub.push(0.0);
            }
        }
    }

    let rss_after_solve_mb = (get_current_rss_kb() as f64) / 1024.0;
    let peak_rss_mb = (get_peak_rss_kb() as f64) / 1024.0;
    let mut warm_slice = if times_ms.len() > 1 {
        times_ms[1..].to_vec()
    } else {
        times_ms.clone()
    };
    let warm_med_ms = median_f64(&mut warm_slice);
    let warm_max_ms = warm_slice.iter().copied().fold(0.0f64, f64::max);
    let med_gap_lb = if dual_gaps_lb.is_empty() {
        -1.0
    } else {
        median_f64(&mut dual_gaps_lb)
    };
    let med_gap_ub = if dual_gaps_ub.is_empty() {
        -1.0
    } else {
        median_f64(&mut dual_gaps_ub)
    };
    let bpe_graph = if m > 0 {
        (rss_after_graph_mb * 1024.0 * 1024.0) / (m as f64)
    } else {
        0.0
    };
    let bpe_peak = if m > 0 {
        (peak_rss_mb * 1024.0 * 1024.0) / (m as f64)
    } else {
        0.0
    };

    println!(
        "{{\"kind\":\"directed\",\"topology\":\"{}\",\"n\":{},\"m\":{},\"avg_out\":{:.2},\
         \"regime\":\"{}\",\"root_mode\":\"{}\",\"queries\":{},\"reachable_nodes\":{},\
         \"gen_ms\":{:.2},\"graph_build_ms\":{:.2},\"cold_ms\":{:.3},\
         \"warm_median_ms\":{:.3},\"warm_max_ms\":{:.3},\
         \"rss_graph_mb\":{:.2},\"rss_solve_mb\":{:.2},\"peak_rss_mb\":{:.2},\
         \"bytes_per_edge_graph\":{:.1},\"bytes_per_edge_peak\":{:.1},\
         \"num_prized\":{},\"selected_nodes\":{},\"selected_edges\":{},\
         \"objective\":{:.6},\"dual_bound\":{},\"dual_gap_lb_pct\":{:.4},\"dual_gap_ub_pct\":{:.4}}}",
        cli.topology,
        n,
        m,
        (m as f64) / (n.max(1) as f64),
        cli.regime,
        cli.root_mode,
        num_q,
        reach.len(),
        gen_ms,
        graph_build_ms,
        cold_ms,
        warm_med_ms,
        warm_max_ms,
        rss_after_graph_mb,
        rss_after_solve_mb,
        peak_rss_mb,
        bpe_graph,
        bpe_peak,
        last_num_prized,
        last_sel_nodes,
        last_sel_edges,
        last_obj,
        last_lb
            .map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "null".to_string()),
        med_gap_lb,
        med_gap_ub
    );
}

fn run_planted(cli: &Cli, directed: bool) {
    let mut rng = Rng::new(cli.seed);
    let t_gen = Instant::now();
    let (n, mut endpoints, mut costs) = if directed {
        let inst = match cli.topology.as_str() {
            "bio_signaling_modules" => gen_dir_bio_signaling_modules(cli.n, cli.m, &mut rng),
            "bio_hybrid_ppi_grn" => gen_dir_bio_hybrid_ppi_grn(cli.n, cli.m, &mut rng),
            _ => gen_dir_bio_bowtie_pkn(cli.n, cli.m, &mut rng),
        };
        (inst.num_nodes, inst.endpoints, inst.costs)
    } else {
        match cli.topology.as_str() {
            "bio_modular_pathways" => gen_undir_bio_modular_pathways(cli.n, cli.m, &mut rng),
            "bio_dense_ppi" => gen_undir_bio_dense_ppi(cli.n, cli.m, &mut rng),
            _ => gen_undir_bio_ppi_scalefree(cli.n, cli.m, &mut rng),
        }
    };
    let planted = plant_signaling_tree(
        n,
        &mut endpoints,
        &mut costs,
        directed,
        cli.planted_exact,
        &mut rng,
    );
    let m = endpoints.len();
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;

    let (graph_build_ms, solve_ms, sel_nodes, sel_edges_pairs, obj, dual_bound) = if directed {
        let t_b = Instant::now();
        let dg = Arc::new(DiGraph::new(n, endpoints, costs).expect("DiGraph::new failed"));
        black_box(dg.out_degree(planted.root));
        black_box(dg.in_degree(planted.root));
        let mut solver = DiSolver::new(Arc::clone(&dg)).with_extractor(cli.extractor);
        let b_ms = t_b.elapsed().as_secs_f64() * 1e3;

        let t_s = Instant::now();
        let sol = solver
            .prize_collecting_arborescence_sparse(
                &planted.prizes,
                &[],
                RootSpec::Fixed(planted.root),
                Orientation::Out,
            )
            .expect("directed planted solve failed");
        let s_ms = t_s.elapsed().as_secs_f64() * 1e3;

        let ep = dg.endpoints();
        let edges_set: HashSet<(usize, usize)> = sol
            .edge_indices()
            .iter()
            .map(|&ei| (ep[ei][0], ep[ei][1]))
            .collect();
        let nodes_set: HashSet<usize> = sol.node_indices().iter().copied().collect();
        (
            b_ms,
            s_ms,
            nodes_set,
            edges_set,
            sol.objective(),
            sol.dual_bound(),
        )
    } else {
        let t_b = Instant::now();
        let g = Arc::new(Graph::new(n, endpoints, costs).expect("Graph::new failed"));
        let mut solver = Solver::new(Arc::clone(&g));
        let dummy_target = if planted.root == 0 && n > 1 { 1 } else { 0 };
        let _ = solver
            .multi_source_distances(&[planted.root], Some(&[dummy_target]), Some(0.0))
            .expect("warmup failed");
        let b_ms = t_b.elapsed().as_secs_f64() * 1e3;

        let t_s = Instant::now();
        let sol = solver
            .prize_collecting_tree_sparse(&planted.prizes, None, cli.pruning)
            .expect("undirected planted solve failed");
        let s_ms = t_s.elapsed().as_secs_f64() * 1e3;

        let ep = g.endpoints();
        let edges_set: HashSet<(usize, usize)> = sol
            .edge_indices()
            .iter()
            .map(|&ei| (ep[ei][0].min(ep[ei][1]), ep[ei][0].max(ep[ei][1])))
            .collect();
        let nodes_set: HashSet<usize> = sol.node_indices().iter().copied().collect();
        (b_ms, s_ms, nodes_set, edges_set, sol.objective(), None)
    };

    let peak_rss_mb = (get_peak_rss_kb() as f64) / 1024.0;
    let node_f1 = compute_f1(&planted.planted_nodes, &sel_nodes);
    let edge_f1 = compute_f1(&planted.planted_edges, &sel_edges_pairs);
    let gap_vs_planted_pct = 100.0 * (obj - planted.planted_obj) / planted.planted_obj.max(1e-9);
    let dual_gap_lb_pct = dual_bound
        .map(|lb| {
            if lb > 1e-9 {
                100.0 * (obj - lb).max(0.0) / lb
            } else {
                0.0
            }
        })
        .unwrap_or(-1.0);

    println!(
        "{{\"kind\":\"{}\",\"topology\":\"{}\",\"planted_mode\":\"{}\",\
         \"n\":{},\"m\":{},\"gen_ms\":{:.2},\"graph_build_ms\":{:.2},\"solve_ms\":{:.3},\
         \"peak_rss_mb\":{:.2},\"planted_obj\":{:.6},\"objective\":{:.6},\
         \"gap_vs_planted_pct\":{:.4},\"dual_gap_lb_pct\":{:.4},\
         \"node_f1\":{:.4},\"edge_f1\":{:.4},\"selected_nodes\":{},\"selected_edges\":{}}}",
        if directed {
            "planted_directed"
        } else {
            "planted_undirected"
        },
        cli.topology,
        if cli.planted_exact { "exact" } else { "hard" },
        n,
        m,
        gen_ms,
        graph_build_ms,
        solve_ms,
        peak_rss_mb,
        planted.planted_obj,
        obj,
        gap_vs_planted_pct,
        dual_gap_lb_pct,
        node_f1,
        edge_f1,
        sel_nodes.len(),
        sel_edges_pairs.len()
    );
}

fn main() {
    let cli = parse_cli();
    match cli.kind.as_str() {
        "undirected" => run_undirected(&cli),
        "directed" => run_directed(&cli),
        "planted_undirected" => run_planted(&cli, false),
        "planted_directed" => run_planted(&cli, true),
        other => panic!("unknown --kind {other}"),
    }
}
