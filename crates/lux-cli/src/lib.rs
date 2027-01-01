//! Lux v1.0 pure-Rust CLI (`lux`) — Milestone R7-B.
//!
//! Design invariants:
//! - `#![forbid(unsafe_code)]`, zero external crates (pure Rust stdlib + workspace crates only).
//! - Default device is **CPU**; passing `--device cuda` without `--confirm-gpu` exits non-zero
//!   with an explicit GPU safety guard error.
//! - Clean, deterministic JSON output across all subcommands.
#![forbid(unsafe_code)]

pub mod json;

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use lux_giant::exstrata_gate::{
    plan_giant_hardware_budget, GiantModelProfile, HardwareBudgetConfig,
};
use lux_kv::photon_semigroup::PhotonSemigroupConfig;
use lux_kv::ragged::{BackingFormat, RaggedConfig};
use lux_kv::semigroup_v08::SemigroupCompactor;
use lux_math::float_bits::f32_bits_to_f16_bits;
use lux_model::forward::TransformerWeights;
use lux_model::gguf_codec::{
    read_photon_sidecar_tensors, read_sharded_gguf_index, write_photon_sidecar_gguf, F32TensorMap,
    GgufValue, GGUF_DEFAULT_ALIGNMENT,
};
use lux_model::mongrelkv::{
    codec::security::parse_hex_32, decode_hex, load_page, parse_base_fingerprint_arg,
    parse_rope_style, read_hmac_key_file, HydrationReport, MongrelConfig, MongrelRequest,
};
use lux_model::runtime::{LuxRuntime, RuntimeConfig};
use lux_verified_core::quant_pack::{bf16_bytes, k8v4_bytes};
use lux_verified_core::schedule::{groups_for, sched_of_config, Sched};
use lux_verified_core::state_machine::fixes_fixed;

use crate::json::Json;

/// Canonical Lux v1.0 release candidate version string reported by `lux info`.
pub const LUX_VERSION: &str = "v1.0.0";

/// Exact GPU safety guard error message matching `src/photon_r/cli.py`.
pub const GPU_SAFETY_GUARD_MSG: &str =
    "GPU execution blocked by safety guard (RTX 5070 Ti may be occupied). \
     Pass --confirm-gpu explicitly only after confirming GPU availability.";

/// Structured error type for `lux-cli`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliError {
    Usage(String),
    GpuSafetyGuard(String),
    Runtime(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(msg) => write!(f, "usage error: {msg}"),
            Self::GpuSafetyGuard(msg) => write!(f, "safety guard: {msg}"),
            Self::Runtime(msg) => write!(f, "error: {msg}"),
        }
    }
}

impl std::error::Error for CliError {}

/// Outcome of executing a CLI invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliOutput {
    pub stdout: String,
}

/// Strict CPU-default device guard matching `photon_r.cli._guard_device`.
pub fn guard_device(device: &str, confirm_gpu: bool) -> Result<String, CliError> {
    let normalized = device.trim().to_ascii_lowercase();
    if normalized.starts_with("cuda") {
        if !confirm_gpu {
            return Err(CliError::GpuSafetyGuard(GPU_SAFETY_GUARD_MSG.to_string()));
        }
        return Err(CliError::Runtime(
            "CUDA device was confirmed with --confirm-gpu, but this pure-Rust `lux` binary \
             executes on CPU only (no CUDA backend is linked). Use --device cpu."
                .to_string(),
        ));
    }
    if normalized != "cpu" {
        return Err(CliError::Usage(format!(
            "unsupported --device '{device}'; expected 'cpu' or 'cuda'"
        )));
    }
    Ok(normalized)
}

/// Top-level CLI entrypoint operating on argument slices (excluding argv[0]).
pub fn run_from_args(args: &[String]) -> Result<CliOutput, CliError> {
    if args.is_empty() {
        return Err(CliError::Usage(format!(
            "missing subcommand\n\n{}",
            main_help()
        )));
    }

    match args[0].as_str() {
        "-h" | "--help" | "help" => Ok(CliOutput {
            stdout: main_help(),
        }),
        "-V" | "--version" => Ok(CliOutput {
            stdout: format!("lux {LUX_VERSION}"),
        }),
        "info" => cmd_info(&args[1..]),
        "benchmark-cpu" => cmd_benchmark_cpu(&args[1..]),
        "gguf-view" => cmd_gguf_view(&args[1..]),
        "gguf-convert" => cmd_gguf_convert(&args[1..]),
        "giant-plan" => cmd_giant_plan(&args[1..]),
        "gguf-run" => cmd_gguf_run(&args[1..]),
        other => Err(CliError::Usage(format!(
            "unknown subcommand '{other}'\n\n{}",
            main_help()
        ))),
    }
}

fn main_help() -> String {
    format!(
        "lux {LUX_VERSION} — Pure-Rust Lux CLI (CPU-safe default; --confirm-gpu required for CUDA)\n\
         \n\
         USAGE:\n\
         \x20 lux <SUBCOMMAND> [OPTIONS]\n\
         \n\
         SUBCOMMANDS:\n\
         \x20 info           Print version, engine capabilities, verified-core summary, and GPU guard\n\
         \x20 benchmark-cpu  Run deterministic CPU prefill+decode micro-benchmark (PhotonSemigroup & Ragged)\n\
         \x20 gguf-view      Resolve single/multi-shard GGUF index and optionally export manifest JSON\n\
         \x20 gguf-convert   Write .photon-r.gguf sidecar honoring --force-fresh overwrite guard\n\
         \x20 giant-plan     Compute Strata/ExStrata hardware tiering plan for ultra-giant models\n\
         \x20 gguf-run       Run CPU-safe inference via LuxRuntime with schedule & backing format options\n"
    )
}

// ---------------------------------------------------------------------------
// Minimal stdlib flag parser (supports `--flag val` and `--flag=val`)
// ---------------------------------------------------------------------------

fn take_opt_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag_name: &str,
    inline_val: Option<&'a str>,
) -> Result<&'a str, CliError> {
    if let Some(v) = inline_val {
        return Ok(v);
    }
    if *idx + 1 >= args.len() {
        return Err(CliError::Usage(format!(
            "flag '{flag_name}' requires a value"
        )));
    }
    *idx += 1;
    Ok(args[*idx].as_str())
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    if let Some(eq) = arg.find('=') {
        (&arg[..eq], Some(&arg[eq + 1..]))
    } else {
        (arg, None)
    }
}

fn parse_usize_arg(val: &str, flag: &str) -> Result<usize, CliError> {
    val.parse::<usize>()
        .map_err(|_| CliError::Usage(format!("invalid integer for {flag}: '{val}'")))
}

fn parse_f64_arg(val: &str, flag: &str) -> Result<f64, CliError> {
    let parsed = val
        .parse::<f64>()
        .map_err(|_| CliError::Usage(format!("invalid float for {flag}: '{val}'")))?;
    if !parsed.is_finite() {
        return Err(CliError::Usage(format!(
            "{flag} must be a finite number, got '{val}'"
        )));
    }
    Ok(parsed)
}

fn round_f64(x: f64, decimals: u32) -> f64 {
    let factor = 10f64.powi(decimals as i32);
    (x * factor).round() / factor
}

// ---------------------------------------------------------------------------
// 1. `lux info`
// ---------------------------------------------------------------------------

fn cmd_info(args: &[String]) -> Result<CliOutput, CliError> {
    if let Some(arg) = args.first() {
        return match arg.as_str() {
            "-h" | "--help" => Ok(CliOutput {
                stdout: "USAGE: lux info\n\nPrint version, engine capabilities, verified-core summary, default device, and GPU safety guard.".to_string(),
            }),
            other => Err(CliError::Usage(format!(
                "unexpected argument for `lux info`: '{other}'"
            ))),
        };
    }

    let fixes = fixes_fixed();
    let sample_kv_layers: [u64; 8] = [3, 7, 11, 15, 19, 23, 27, 31];
    let sched_c3 = groups_for(Sched::C3, 32, &sample_kv_layers).unwrap_or_default();
    let bf16_b = bf16_bytes(128).unwrap_or(512);
    let k8v4_b = k8v4_bytes(128, 32).unwrap_or(208);
    let k8v4_ratio = if k8v4_b > 0 {
        round_f64(bf16_b as f64 / k8v4_b as f64, 3)
    } else {
        0.0
    };
    let fp16_one_bits = f32_bits_to_f16_bits(1.0f32.to_bits());

    let giant_profiles = [
        ("deepseek-v41", GiantModelProfile::deepseek_v41()),
        ("qwen38-fn", GiantModelProfile::qwen38_fn()),
        ("inkling2-mini", GiantModelProfile::inkling_2_mini()),
        ("qwen35-4b", GiantModelProfile::qwen35_4b()),
    ];

    let doc = Json::object([
        ("binary", Json::str("lux")),
        ("version", Json::str(LUX_VERSION)),
        ("implementation", Json::str("pure-rust-stdlib")),
        ("unsafe_code", Json::str("forbidden")),
        ("external_crates", Json::Uint(0)),
        ("default_device", Json::str("cpu")),
        (
            "gpu_safety_guard",
            Json::object([
                ("active", Json::Bool(true)),
                ("default_device", Json::str("cpu")),
                ("requires_flag", Json::str("--confirm-gpu")),
                ("block_message", Json::str(GPU_SAFETY_GUARD_MSG)),
            ]),
        ),
        (
            "engine_capabilities",
            Json::array([
                Json::str("photon_semigroup_kv_v09"),
                Json::str("ragged_kv_v08"),
                Json::str("k8v4_asymmetric_quantization"),
                Json::str("gated_deltanet_hybrid"),
                Json::str("gguf_v2_v3_sharded_codec"),
                Json::str("photon_sidecar_force_fresh_guard"),
                Json::str("speculative_decode_pld_mtp"),
                Json::str("exstrata_giant_hardware_planner"),
                Json::str("mongrelkv_v2_hydration"),
            ]),
        ),
        (
            "verified_core",
            Json::object([
                ("crate", Json::str("lux-verified-core")),
                ("no_std", Json::Bool(true)),
                ("float_free", Json::Bool(true)),
                ("lean_extraction", Json::str("Charon+Aeneas")),
                (
                    "modules",
                    Json::array([
                        Json::str("descriptor"),
                        Json::str("engram_core"),
                        Json::str("hier"),
                        Json::str("quant_pack"),
                        Json::str("schedule"),
                        Json::str("state_machine"),
                    ]),
                ),
                (
                    "fixes_enabled",
                    Json::object([
                        ("v09_parent_beam_dup", Json::Bool(fixes.v09_parent_beam_dup)),
                        ("v09_mtp_zero_commit", Json::Bool(fixes.v09_mtp_zero_commit)),
                        ("v09_top_k_invalid", Json::Bool(fixes.v09_top_k_invalid)),
                        (
                            "v09_non_monotonic_pos",
                            Json::Bool(fixes.v09_non_monotonic_pos),
                        ),
                        ("eos_in_accepted", Json::Bool(fixes.eos_in_accepted)),
                        ("refresh_overrun", Json::Bool(fixes.refresh_overrun)),
                        ("budget_floor", Json::Bool(fixes.budget_floor)),
                    ]),
                ),
                (
                    "sched_c3_32l_sample",
                    Json::array(
                        sched_c3
                            .into_iter()
                            .map(|(lid, g)| Json::array([Json::Uint(lid), Json::Uint(g)])),
                    ),
                ),
                ("bf16_bytes_d128", Json::Uint(bf16_b)),
                ("k8v4_bytes_d128_g32", Json::Uint(k8v4_b)),
                ("k8v4_compression_ratio", Json::Float(k8v4_ratio)),
                ("ieee754_f16_one_bits", Json::Uint(u64::from(fp16_one_bits))),
            ]),
        ),
        (
            "giant_model_profiles",
            Json::array(giant_profiles.into_iter().map(|(cli_id, p)| {
                Json::object([
                    ("cli_id", Json::str(cli_id)),
                    ("name", Json::str(p.name.clone())),
                    ("num_hidden_layers", Json::Uint(p.num_hidden_layers as u64)),
                    ("hidden_size", Json::Uint(p.hidden_size as u64)),
                    ("num_kv_planes", Json::Uint(p.num_kv_planes as u64)),
                    (
                        "max_position_embeddings",
                        Json::Uint(p.max_position_embeddings as u64),
                    ),
                    ("is_moe", Json::Bool(p.is_moe())),
                ])
            })),
        ),
    ]);

    Ok(CliOutput {
        stdout: doc.to_pretty_string(),
    })
}

// ---------------------------------------------------------------------------
// 2. `lux benchmark-cpu [--steps N]`
// ---------------------------------------------------------------------------

fn cmd_benchmark_cpu(args: &[String]) -> Result<CliOutput, CliError> {
    let mut steps: usize = 12;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-h" | "--help" => {
                return Ok(CliOutput {
                    stdout: "USAGE: lux benchmark-cpu [--steps N]\n\nRun deterministic CPU prefill+decode micro-benchmark using PhotonSemigroup and Ragged KV caches.".to_string(),
                });
            }
            "--steps" => {
                let raw = take_opt_value(args, &mut i, "--steps", inline)?;
                steps = parse_usize_arg(raw, "--steps")?;
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unexpected argument for `lux benchmark-cpu`: '{other}'"
                )));
            }
        }
        i += 1;
    }

    if steps == 0 {
        return Err(CliError::Usage("--steps must be >= 1".to_string()));
    }
    let dev = guard_device("cpu", false)?;

    // Deterministic miniature Qwen3.5 Hybrid model (3 DeltaNet + 1 FullAttention layer)
    let vocab_size = 128usize;
    let weights =
        TransformerWeights::synthetic_qwen35_hybrid(vocab_size, 4, 32, 64, 4, 2, 8, 8, 2026);
    let model_name = weights.profile.name.clone();
    let num_layers = weights.profile.num_hidden_layers;
    let prompt: Vec<u32> = (0..24usize)
        .map(|t| ((t * 7 + 3) % vocab_size) as u32)
        .collect();

    // Benchmark 1: PhotonSemigroup v0.9 KV cache
    let ps_cfg = PhotonSemigroupConfig {
        block_size: 8,
        parent_group: 2,
        sink_tokens: 4,
        recent_window: 8,
        ..PhotonSemigroupConfig::default()
    };
    let mut ps_rt_cfg = RuntimeConfig::photon_semigroup(ps_cfg);
    ps_rt_cfg.prefill_chunk_size = 12;
    let ps_rt = LuxRuntime::new(weights.clone(), ps_rt_cfg);
    let ps_t0 = Instant::now();
    let ps_res = ps_rt
        .generate_greedy(&prompt, steps)
        .map_err(|e| CliError::Runtime(format!("PhotonSemigroup benchmark failed: {e}")))?;
    let ps_elapsed_s = ps_t0.elapsed().as_secs_f64();
    let ps_tok_s = if ps_elapsed_s > 0.0 {
        ps_res.generated_tokens.len() as f64 / ps_elapsed_s
    } else {
        0.0
    };

    // Benchmark 2: Ragged v0.8 KV cache with k8v4 backing + semigroup compaction
    let rag_cfg = RaggedConfig {
        block_size: 8,
        sink_tokens: 4,
        recent_window_tokens: 8,
        backing_format: BackingFormat::K8V4,
        backing_quant_group_size: 8,
        compact_group: 2,
        ..RaggedConfig::default()
    };
    let mut rag_rt_cfg = RuntimeConfig::ragged(rag_cfg);
    rag_rt_cfg.prefill_chunk_size = 12;
    let rag_rt = LuxRuntime::new(weights, rag_rt_cfg);
    let rag_t0 = Instant::now();
    let rag_res = rag_rt
        .generate_greedy(&prompt, steps)
        .map_err(|e| CliError::Runtime(format!("Ragged benchmark failed: {e}")))?;
    let rag_elapsed_s = rag_t0.elapsed().as_secs_f64();
    let rag_tok_s = if rag_elapsed_s > 0.0 {
        rag_res.generated_tokens.len() as f64 / rag_elapsed_s
    } else {
        0.0
    };

    let doc = Json::object([
        ("version", Json::str(LUX_VERSION)),
        ("device", Json::str(dev)),
        ("model", Json::str(model_name)),
        ("num_layers", Json::Uint(num_layers as u64)),
        ("prompt_tokens", Json::Uint(prompt.len() as u64)),
        ("steps", Json::Uint(steps as u64)),
        (
            "photon_semigroup",
            Json::object([
                ("cache_engine", Json::str("PhotonSemigroup")),
                ("prompt_tokens", Json::Uint(ps_res.prompt_len as u64)),
                (
                    "generated_tokens",
                    Json::Uint(ps_res.generated_tokens.len() as u64),
                ),
                ("forward_passes", Json::Uint(ps_res.forward_passes as u64)),
                ("prefill_chunks", Json::Uint(ps_res.prefill_chunks as u64)),
                (
                    "elapsed_ms",
                    Json::Float(round_f64(ps_elapsed_s * 1000.0, 3)),
                ),
                ("decode_tokens_per_sec", Json::Float(round_f64(ps_tok_s, 2))),
                (
                    "generated_ids",
                    Json::array(
                        ps_res
                            .generated_tokens
                            .iter()
                            .map(|&t| Json::Uint(u64::from(t))),
                    ),
                ),
            ]),
        ),
        (
            "ragged",
            Json::object([
                ("cache_engine", Json::str("Ragged")),
                ("backing_format", Json::str("k8v4")),
                ("compact_group", Json::Uint(2)),
                ("prompt_tokens", Json::Uint(rag_res.prompt_len as u64)),
                (
                    "generated_tokens",
                    Json::Uint(rag_res.generated_tokens.len() as u64),
                ),
                ("forward_passes", Json::Uint(rag_res.forward_passes as u64)),
                ("prefill_chunks", Json::Uint(rag_res.prefill_chunks as u64)),
                (
                    "elapsed_ms",
                    Json::Float(round_f64(rag_elapsed_s * 1000.0, 3)),
                ),
                (
                    "decode_tokens_per_sec",
                    Json::Float(round_f64(rag_tok_s, 2)),
                ),
                (
                    "generated_ids",
                    Json::array(
                        rag_res
                            .generated_tokens
                            .iter()
                            .map(|&t| Json::Uint(u64::from(t))),
                    ),
                ),
            ]),
        ),
    ]);

    Ok(CliOutput {
        stdout: doc.to_pretty_string(),
    })
}

// ---------------------------------------------------------------------------
// 3. `lux gguf-view --gguf <path> [--sidecar <path>] [--manifest-out <path>]`
// ---------------------------------------------------------------------------

fn cmd_gguf_view(args: &[String]) -> Result<CliOutput, CliError> {
    let mut gguf: Option<PathBuf> = None;
    let mut sidecar: Option<PathBuf> = None;
    let mut manifest_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-h" | "--help" => {
                return Ok(CliOutput {
                    stdout: "USAGE: lux gguf-view --gguf <path> [--sidecar <path>] [--manifest-out <path>]".to_string(),
                });
            }
            "--gguf" => {
                gguf = Some(PathBuf::from(take_opt_value(
                    args, &mut i, "--gguf", inline,
                )?));
            }
            "--sidecar" => {
                sidecar = Some(PathBuf::from(take_opt_value(
                    args,
                    &mut i,
                    "--sidecar",
                    inline,
                )?));
            }
            "--manifest-out" => {
                manifest_out = Some(PathBuf::from(take_opt_value(
                    args,
                    &mut i,
                    "--manifest-out",
                    inline,
                )?));
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unexpected argument for `lux gguf-view`: '{other}'"
                )));
            }
        }
        i += 1;
    }

    let gguf_path =
        gguf.ok_or_else(|| CliError::Usage("`lux gguf-view` requires --gguf <path>".to_string()))?;

    let index = read_sharded_gguf_index(&gguf_path, true, false)
        .map_err(|e| CliError::Runtime(format!("failed to read GGUF index: {e}")))?;

    let sidecar_tensor_count = if let Some(sc_path) = &sidecar {
        let (_hdr, tensors) = read_photon_sidecar_tensors(sc_path)
            .map_err(|e| CliError::Runtime(format!("failed to read sidecar GGUF: {e}")))?;
        Some(tensors.len() as u64)
    } else {
        None
    };

    let shards_json = Json::array(index.shards.iter().map(|s| {
        Json::object([
            ("index", Json::Uint(s.index as u64)),
            ("path", Json::str(s.path.display().to_string())),
            ("file_size", Json::Uint(s.file_size)),
            ("tensor_count", Json::Uint(s.tensor_count)),
            ("data_offset", Json::Uint(s.data_offset)),
            ("alignment", Json::Uint(s.alignment)),
        ])
    }));

    if let Some(m_path) = &manifest_out {
        if let Some(parent) = m_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    CliError::Runtime(format!(
                        "failed to create manifest directory '{}': {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        let manifest_doc = Json::object([
            ("lux_version", Json::str(LUX_VERSION)),
            (
                "primary_path",
                Json::str(index.primary_path.display().to_string()),
            ),
            (
                "gguf_version",
                Json::Uint(u64::from(index.primary_header.version)),
            ),
            (
                "architecture",
                Json::str(index.primary_header.architecture()),
            ),
            (
                "has_embedded_photon",
                Json::Bool(index.primary_header.has_embedded_photon()),
            ),
            ("split_count", Json::Uint(index.split_count as u64)),
            ("shard_count", Json::Uint(index.shards.len() as u64)),
            ("shards_complete", Json::Bool(index.complete())),
            ("tensor_count", Json::Uint(index.total_tensors)),
            ("total_bytes", Json::Uint(index.total_bytes)),
            ("shards", shards_json.clone()),
            (
                "tensors",
                Json::array(index.tensor_map.values().map(|loc| {
                    Json::object([
                        ("name", Json::str(loc.info.name.clone())),
                        ("shard_index", Json::Uint(loc.shard_index as u64)),
                        ("ggml_type", Json::Uint(u64::from(loc.info.ggml_type))),
                        (
                            "dims",
                            Json::array(loc.info.dims.iter().map(|&d| Json::Uint(d))),
                        ),
                        ("absolute_offset", Json::Uint(loc.absolute_offset)),
                    ])
                })),
            ),
        ]);
        fs::write(m_path, format!("{}\n", manifest_doc.to_pretty_string())).map_err(|e| {
            CliError::Runtime(format!(
                "failed to write manifest '{}': {e}",
                m_path.display()
            ))
        })?;
    }

    let summary = Json::object([
        ("gguf_path", Json::str(gguf_path.display().to_string())),
        (
            "primary_path",
            Json::str(index.primary_path.display().to_string()),
        ),
        (
            "sidecar_path",
            match &sidecar {
                Some(p) => Json::str(p.display().to_string()),
                None => Json::Null,
            },
        ),
        (
            "sidecar_photon_tensors",
            match sidecar_tensor_count {
                Some(n) => Json::Uint(n),
                None => Json::Null,
            },
        ),
        (
            "manifest_out",
            match &manifest_out {
                Some(p) => Json::str(p.display().to_string()),
                None => Json::Null,
            },
        ),
        (
            "gguf_version",
            Json::Uint(u64::from(index.primary_header.version)),
        ),
        (
            "architecture",
            Json::str(index.primary_header.architecture()),
        ),
        (
            "has_embedded_photon",
            Json::Bool(index.primary_header.has_embedded_photon()),
        ),
        ("is_sharded", Json::Bool(index.is_sharded())),
        ("split_count", Json::Uint(index.split_count as u64)),
        ("shard_count", Json::Uint(index.shards.len() as u64)),
        ("shards_complete", Json::Bool(index.complete())),
        (
            "missing_shards",
            Json::array(
                index
                    .missing_indices
                    .iter()
                    .map(|&idx_num| Json::Uint(idx_num as u64)),
            ),
        ),
        ("tensor_count", Json::Uint(index.total_tensors)),
        ("total_bytes", Json::Uint(index.total_bytes)),
        ("shards", shards_json),
    ]);

    Ok(CliOutput {
        stdout: summary.to_pretty_string(),
    })
}

// ---------------------------------------------------------------------------
// 4. `lux gguf-convert --gguf <path> --mode sidecar --out <path> [--force-fresh]`
// ---------------------------------------------------------------------------

fn cmd_gguf_convert(args: &[String]) -> Result<CliOutput, CliError> {
    let mut gguf: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut mode = String::from("sidecar");
    let mut force_fresh = false;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-h" | "--help" => {
                return Ok(CliOutput {
                    stdout: "USAGE: lux gguf-convert --gguf <path> --mode sidecar --out <path> [--force-fresh]".to_string(),
                });
            }
            "--gguf" => {
                gguf = Some(PathBuf::from(take_opt_value(
                    args, &mut i, "--gguf", inline,
                )?));
            }
            "--out" => {
                out = Some(PathBuf::from(take_opt_value(
                    args, &mut i, "--out", inline,
                )?));
            }
            "--mode" => {
                mode = take_opt_value(args, &mut i, "--mode", inline)?.to_string();
            }
            "--force-fresh" => {
                if inline.is_some() {
                    return Err(CliError::Usage(
                        "--force-fresh does not accept a value".to_string(),
                    ));
                }
                force_fresh = true;
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unexpected argument for `lux gguf-convert`: '{other}'"
                )));
            }
        }
        i += 1;
    }

    let gguf_path = gguf
        .ok_or_else(|| CliError::Usage("`lux gguf-convert` requires --gguf <path>".to_string()))?;
    let out_path =
        out.ok_or_else(|| CliError::Usage("`lux gguf-convert` requires --out <path>".to_string()))?;
    if mode != "sidecar" {
        return Err(CliError::Usage(format!(
            "unsupported --mode '{mode}'; pure-Rust `lux gguf-convert` supports --mode sidecar"
        )));
    }

    let index = read_sharded_gguf_index(&gguf_path, true, false)
        .map_err(|e| CliError::Runtime(format!("failed to read input GGUF: {e}")))?;
    let existed_before = out_path.exists();

    let (tensors, adapter_source): (F32TensorMap, &str) = if !force_fresh
        && index.primary_header.has_embedded_photon()
    {
        let (_hdr, embedded) = read_photon_sidecar_tensors(&index.primary_path).map_err(|e| {
            CliError::Runtime(format!("failed to read embedded photon tensors: {e}"))
        })?;
        if embedded.is_empty() {
            (default_fresh_sidecar_tensors(), "fresh_identity")
        } else {
            (embedded, "embedded_gguf")
        }
    } else {
        (default_fresh_sidecar_tensors(), "fresh_identity")
    };

    let mut meta = BTreeMap::new();
    meta.insert(
        "photon_r.source_architecture".to_string(),
        GgufValue::String(index.primary_header.architecture().to_string()),
    );
    meta.insert(
        "photon_r.source_split_count".to_string(),
        GgufValue::Uint64(index.split_count as u64),
    );
    meta.insert(
        "photon_r.source_total_tensors".to_string(),
        GgufValue::Uint64(index.total_tensors),
    );
    meta.insert(
        "photon_r.cli_version".to_string(),
        GgufValue::String(LUX_VERSION.to_string()),
    );

    let written_path = write_photon_sidecar_gguf(
        &out_path,
        &meta,
        &tensors,
        GGUF_DEFAULT_ALIGNMENT,
        force_fresh,
    )
    .map_err(|e| CliError::Runtime(e.to_string()))?;

    let out_bytes = fs::metadata(&written_path)
        .map_err(|e| CliError::Runtime(format!("failed to stat output sidecar: {e}")))?
        .len();

    let doc = Json::object([
        ("mode", Json::str(mode)),
        (
            "primary_shard",
            Json::str(index.primary_path.display().to_string()),
        ),
        (
            "architecture",
            Json::str(index.primary_header.architecture()),
        ),
        ("split_count", Json::Uint(index.split_count as u64)),
        ("shards_complete", Json::Bool(index.complete())),
        ("output", Json::str(written_path.display().to_string())),
        ("bytes", Json::Uint(out_bytes)),
        ("tensor_count", Json::Uint(tensors.len() as u64)),
        ("adapter_source", Json::str(adapter_source)),
        ("force_fresh", Json::Bool(force_fresh)),
        ("overwrote_existing", Json::Bool(existed_before)),
    ]);

    Ok(CliOutput {
        stdout: doc.to_pretty_string(),
    })
}

fn default_fresh_sidecar_tensors() -> F32TensorMap {
    let mut map = BTreeMap::new();
    map.insert(
        "photon.layer0.salience_weight".to_string(),
        (vec![2, 8], vec![1.0f32; 16]),
    );
    map.insert(
        "photon.layer0.salience_bias".to_string(),
        (vec![2], vec![0.0f32; 2]),
    );
    map
}

// ---------------------------------------------------------------------------
// 5. `lux giant-plan --model <deepseek-v41|qwen38-fn|inkling2-mini> --vram-gb <f64> --ram-gb <f64>`
// ---------------------------------------------------------------------------

fn cmd_giant_plan(args: &[String]) -> Result<CliOutput, CliError> {
    let mut model = String::from("deepseek-v41");
    let mut vram_gb: f64 = 16.0;
    let mut ram_gb: f64 = 64.0;
    let mut reserve_vram_gb: f64 = 1.5;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-h" | "--help" => {
                return Ok(CliOutput {
                    stdout: "USAGE: lux giant-plan --model <deepseek-v41|qwen38-fn|inkling2-mini> --vram-gb <f64> --ram-gb <f64> [--reserve-vram-gb <f64>]".to_string(),
                });
            }
            "--model" => {
                model = take_opt_value(args, &mut i, "--model", inline)?.to_string();
            }
            "--vram-gb" => {
                let raw = take_opt_value(args, &mut i, "--vram-gb", inline)?;
                vram_gb = parse_f64_arg(raw, "--vram-gb")?;
            }
            "--ram-gb" => {
                let raw = take_opt_value(args, &mut i, "--ram-gb", inline)?;
                ram_gb = parse_f64_arg(raw, "--ram-gb")?;
            }
            "--reserve-vram-gb" => {
                let raw = take_opt_value(args, &mut i, "--reserve-vram-gb", inline)?;
                reserve_vram_gb = parse_f64_arg(raw, "--reserve-vram-gb")?;
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unexpected argument for `lux giant-plan`: '{other}'"
                )));
            }
        }
        i += 1;
    }

    let profile = match model.to_ascii_lowercase().as_str() {
        "deepseek-v41" => GiantModelProfile::deepseek_v41(),
        "qwen38-fn" => GiantModelProfile::qwen38_fn(),
        "inkling2-mini" | "inkling-2-mini" => GiantModelProfile::inkling_2_mini(),
        "qwen35-4b" => GiantModelProfile::qwen35_4b(),
        other => {
            return Err(CliError::Usage(format!(
                "unsupported --model '{other}'; expected one of: deepseek-v41, qwen38-fn, inkling2-mini, qwen35-4b"
            )));
        }
    };

    let hw = HardwareBudgetConfig {
        vram_gb,
        ram_gb,
        reserve_vram_gb,
    };
    let plan = plan_giant_hardware_budget(&profile, &hw)
        .map_err(|e| CliError::Runtime(format!("giant hardware planner failed: {e}")))?;

    let doc = Json::object([
        ("model_name", Json::str(plan.model_name)),
        ("vram_gb", Json::Float(plan.vram_gb)),
        ("ram_gb", Json::Float(plan.ram_gb)),
        ("kv_format", Json::str(plan.kv_format.as_str())),
        (
            "recommended_max_context",
            Json::Uint(plan.recommended_max_context as u64),
        ),
        ("lux_semigroup_ratio", Json::Float(plan.lux_semigroup_ratio)),
        ("kva_split_layer", Json::Uint(plan.kva_split_layer as u64)),
        ("kva_exact_suffix", Json::Uint(plan.kva_exact_suffix as u64)),
        (
            "moe_tail_skip_k",
            match plan.moe_tail_skip_k {
                Some(k) => Json::Uint(k as u64),
                None => Json::Null,
            },
        ),
        (
            "vram_hot_expert_slots",
            Json::Uint(plan.vram_hot_expert_slots as u64),
        ),
        (
            "total_routed_experts",
            Json::Uint(plan.total_routed_experts as u64),
        ),
        (
            "estimated_expert_ram_gb",
            Json::Float(round_f64(plan.estimated_expert_ram_gb, 3)),
        ),
        (
            "enable_async_kv_prefetch",
            Json::Bool(plan.enable_async_kv_prefetch),
        ),
        (
            "enable_boundary_cache",
            Json::Bool(plan.enable_boundary_cache),
        ),
        ("ssd_cold_table_note", Json::str(plan.ssd_cold_table_note)),
    ]);

    Ok(CliOutput {
        stdout: doc.to_pretty_string(),
    })
}

// ---------------------------------------------------------------------------
// 6. `lux gguf-run`
// ---------------------------------------------------------------------------

fn parse_sched_arg(raw: &str) -> Result<(Sched, &'static str), CliError> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "none" => Ok((Sched::None, "none")),
        "a" | "sched_a" => Ok((sched_of_config(b"a"), "a")),
        "b" | "sched_b" => Ok((sched_of_config(b"b"), "b")),
        "c3" | "sched_c3" => Ok((sched_of_config(b"c3"), "c3")),
        _ => Err(CliError::Usage(format!(
            "unsupported --sched '{raw}'; expected one of: none, a, b, c3"
        ))),
    }
}

fn encode_prompt_bytes(prompt: &str, vocab_size: usize) -> Vec<u32> {
    let vs = vocab_size.max(2) as u32;
    let mut ids: Vec<u32> = prompt
        .bytes()
        .map(|b| (u32::from(b) % (vs - 1)) + 1)
        .collect();
    if ids.is_empty() {
        ids.push(1);
    }
    ids
}

fn parse_u32_arg(val: &str, flag: &str) -> Result<u32, CliError> {
    let trimmed = val.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16)
    } else {
        trimmed.parse::<u32>()
    }
    .map_err(|_| CliError::Usage(format!("invalid u32 for {flag}: '{val}'")))
}

#[derive(Default)]
struct MongrelCliArgs {
    allowed_dirs: Vec<PathBuf>,
    page_path: Option<PathBuf>,
    prefix_prompt: Option<String>,
    pos_offset: Option<u32>,
    captured_origin: Option<u32>,
    expected_crc32: Option<u32>,
    expected_sha256: Option<String>,
    system_prompt: Option<String>,
    system_prompt_sha256: Option<String>,
    base_fingerprint: Option<String>,
    tenant_id: Option<String>,
    require_manifest: bool,
    require_checksum: bool,
    require_system_prompt_sha256: bool,
    expected_base_fingerprint: Option<String>,
    expected_model_fingerprint: Option<String>,
    expected_tokenizer_fingerprint: Option<String>,
    expected_adapter_fingerprint: Option<String>,
    require_folded_rv: bool,
    require_unfolded_rv: bool,
    hmac_key_file: Option<PathBuf>,
    rope_base: Option<f64>,
    rope_dim: Option<u32>,
    rope_style: Option<String>,
    strict_disk_reverify: bool,
}

impl MongrelCliArgs {
    fn has_any_option(&self) -> bool {
        self.page_path.is_some()
            || self.prefix_prompt.is_some()
            || self.pos_offset.is_some()
            || self.captured_origin.is_some()
            || self.expected_crc32.is_some()
            || self.expected_sha256.is_some()
            || self.system_prompt.is_some()
            || self.system_prompt_sha256.is_some()
            || self.base_fingerprint.is_some()
            || self.tenant_id.is_some()
            || self.require_manifest
            || self.require_checksum
            || self.require_system_prompt_sha256
            || self.expected_base_fingerprint.is_some()
            || self.expected_model_fingerprint.is_some()
            || self.expected_tokenizer_fingerprint.is_some()
            || self.expected_adapter_fingerprint.is_some()
            || self.require_folded_rv
            || self.require_unfolded_rv
            || self.hmac_key_file.is_some()
            || self.rope_base.is_some()
            || self.rope_dim.is_some()
            || self.rope_style.is_some()
            || self.strict_disk_reverify
    }

    fn has_per_page_option(&self) -> bool {
        self.prefix_prompt.is_some()
            || self.pos_offset.is_some()
            || self.captured_origin.is_some()
            || self.expected_crc32.is_some()
            || self.expected_sha256.is_some()
            || self.system_prompt.is_some()
            || self.system_prompt_sha256.is_some()
            || self.base_fingerprint.is_some()
            || self.tenant_id.is_some()
    }
}

fn build_mongrel_state(
    m: &MongrelCliArgs,
    gguf_path: Option<&Path>,
) -> Result<Option<(MongrelConfig, Option<MongrelRequest>)>, CliError> {
    if m.allowed_dirs.is_empty() {
        if m.has_any_option() {
            return Err(CliError::Runtime(
                "mongrel_kv disabled: pass --enable-mongrel-kv-dir <dir> to enable".to_string(),
            ));
        }
        return Ok(None);
    }

    for dir in &m.allowed_dirs {
        let meta = fs::symlink_metadata(dir).map_err(|e| {
            CliError::Runtime(format!(
                "invalid --enable-mongrel-kv-dir '{}': {e}",
                dir.display()
            ))
        })?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(CliError::Runtime(format!(
                "--enable-mongrel-kv-dir '{}' must be a real non-symlink directory",
                dir.display()
            )));
        }
    }

    if m.require_folded_rv && m.require_unfolded_rv {
        return Err(CliError::Usage(
            "--mongrel-kv-require-folded-rv and --mongrel-kv-require-unfolded-rv conflict"
                .to_string(),
        ));
    }

    let env_hmac = std::env::var("MONGREL_KV_HMAC_KEY_HEX")
        .ok()
        .filter(|s| !s.trim().is_empty());
    if m.hmac_key_file.is_some() && env_hmac.is_some() {
        return Err(CliError::Runtime(
            "cannot set both --mongrel-kv-hmac-key-file and MONGREL_KV_HMAC_KEY_HEX".to_string(),
        ));
    }
    let hmac_key = if let Some(ref kf) = m.hmac_key_file {
        Some(
            read_hmac_key_file(kf, "--mongrel-kv-hmac-key-file")
                .map_err(|e| CliError::Runtime(e.to_string()))?,
        )
    } else if let Some(ref hex) = env_hmac {
        Some(
            decode_hex(hex, "MONGREL_KV_HMAC_KEY_HEX")
                .map_err(|e| CliError::Runtime(e.to_string()))?,
        )
    } else {
        None
    };

    let mut cfg = MongrelConfig {
        allowed_dirs: m.allowed_dirs.clone(),
        strict_disk_reverify: m.strict_disk_reverify,
        ..MongrelConfig::default()
    };
    cfg.policy.require_manifest = m.require_manifest;
    cfg.policy.require_checksum = m.require_checksum;
    cfg.policy.require_system_prompt_sha256 = m.require_system_prompt_sha256;
    cfg.policy.manifest_hmac_key = hmac_key;
    if m.require_folded_rv {
        cfg.policy.expected_is_oscar_rv_folded = Some(true);
    } else if m.require_unfolded_rv {
        cfg.policy.expected_is_oscar_rv_folded = Some(false);
    }

    if let Some(ref raw_bfp) = m.expected_base_fingerprint {
        let (vo, folded) =
            parse_base_fingerprint_arg(raw_bfp).map_err(|e| CliError::Runtime(e.to_string()))?;
        cfg.policy.expected_base_fingerprint = Some(vo);
        if let Some(f) = folded {
            if cfg
                .policy
                .expected_is_oscar_rv_folded
                .is_some_and(|existing| existing != f)
            {
                return Err(CliError::Runtime(
                    "expected_base_fingerprint file conflicts with --mongrel-kv-require-(un)folded-rv"
                        .to_string(),
                ));
            }
            cfg.policy.expected_is_oscar_rv_folded = Some(f);
        }
    }

    for (val, label, dst) in [
        (
            &m.expected_model_fingerprint,
            "--mongrel-kv-expected-model-fingerprint",
            &mut cfg.policy.expected_model_fingerprint,
        ),
        (
            &m.expected_tokenizer_fingerprint,
            "--mongrel-kv-expected-tokenizer-fingerprint",
            &mut cfg.policy.expected_tokenizer_fingerprint,
        ),
        (
            &m.expected_adapter_fingerprint,
            "--mongrel-kv-expected-adapter-fingerprint",
            &mut cfg.policy.expected_adapter_fingerprint,
        ),
    ] {
        if let Some(hex) = val {
            parse_hex_32(hex, label).map_err(|e| CliError::Runtime(e.to_string()))?;
            *dst = Some(hex.trim().to_ascii_lowercase());
        }
    }

    if let Some(base) = m.rope_base {
        if !base.is_finite() || base <= 1.0 {
            return Err(CliError::Usage(format!(
                "--mongrel-kv-rope-base must be finite and > 1.0, got {base}"
            )));
        }
        cfg.rope_base = Some(base);
    }
    if let Some(dim) = m.rope_dim {
        if dim == 0 || !dim.is_multiple_of(2) {
            return Err(CliError::Usage(format!(
                "--mongrel-kv-rope-dim must be positive and even, got {dim}"
            )));
        }
        cfg.rope_dim = Some(dim);
    }
    if let Some(ref style) = m.rope_style {
        cfg.rope_style = Some(parse_rope_style(style).map_err(|e| CliError::Usage(e.to_string()))?);
    }

    if let Some(gp) = gguf_path {
        cfg.apply_model_dir_base_fingerprint(gp)
            .map_err(|e| CliError::Runtime(e.to_string()))?;
    }

    let Some(ref page_path) = m.page_path else {
        if m.has_per_page_option() {
            return Err(CliError::Usage(
                "per-page --mongrel-kv-* options require --mongrel-kv-page <path>".to_string(),
            ));
        }
        return Ok(Some((cfg, None)));
    };

    if let Some(ref pfx) = m.prefix_prompt {
        if pfx.is_empty() {
            return Err(CliError::Usage(
                "--mongrel-kv-prefix-prompt must not be empty".to_string(),
            ));
        }
    }
    let pos_offset = m.pos_offset.unwrap_or(0);
    if pos_offset > 0 && m.prefix_prompt.is_none() {
        return Err(CliError::Usage(
            "--mongrel-kv-pos-offset > 0 requires --mongrel-kv-prefix-prompt".to_string(),
        ));
    }
    if pos_offset == 0 && m.prefix_prompt.is_some() {
        return Err(CliError::Usage(
            "--mongrel-kv-prefix-prompt requires matching --mongrel-kv-pos-offset > 0".to_string(),
        ));
    }

    let req = MongrelRequest {
        page_path: page_path.clone(),
        pos_offset,
        captured_origin: m.captured_origin,
        expected_crc32: m.expected_crc32,
        expected_sha256: m.expected_sha256.clone(),
        system_prompt: m.system_prompt.clone(),
        system_prompt_sha256: m.system_prompt_sha256.clone(),
        base_fingerprint: m.base_fingerprint.clone(),
        tenant_id: m.tenant_id.clone(),
        rope_base: cfg.rope_base,
        rope_dim: cfg.rope_dim,
        rope_style: cfg.rope_style,
    };
    Ok(Some((cfg, Some(req))))
}

fn cmd_gguf_run(args: &[String]) -> Result<CliOutput, CliError> {
    let mut gguf: Option<PathBuf> = None;
    let mut device = String::from("cpu");
    let mut confirm_gpu = false;
    let mut model_arch = String::from("qwen35-hybrid");
    let mut sched_raw = String::from("none");
    let mut backing_raw = String::from("k8v4");
    let mut cache_mode = String::from("ragged");
    let mut prompt: Option<String> = None;
    let mut prompt_file: Option<PathBuf> = None;
    let mut max_new_tokens: usize = 8;
    let mut block_size: usize = 8;
    let mut recent_window: usize = 16;
    let mut mongrel = MongrelCliArgs::default();

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-h" | "--help" => {
                return Ok(CliOutput {
                    stdout:
                        "USAGE: lux gguf-run [--gguf <path>] [--device cpu|cuda] [--confirm-gpu] \
                             [--model-arch qwen35-hybrid|qwen25-dense] \
                             [--sched none|a|b|c3] [--backing-format k8v4|bf16|k8|k4|f32|none] \
                             [--cache-mode ragged|photon] [--prompt <str>] [--prompt-file <path>] \
                             [--max-new-tokens N] [--block-size N] [--recent-window N] \
                             [--enable-mongrel-kv-dir <dir> --mongrel-kv-page <path> [--mongrel-kv-strict-disk-reverify] ...]"
                            .to_string(),
                });
            }
            "--gguf" => {
                gguf = Some(PathBuf::from(take_opt_value(
                    args, &mut i, "--gguf", inline,
                )?));
            }
            "--device" => {
                device = take_opt_value(args, &mut i, "--device", inline)?.to_string();
            }
            "--confirm-gpu" => {
                if inline.is_some() {
                    return Err(CliError::Usage(
                        "--confirm-gpu does not accept a value".to_string(),
                    ));
                }
                confirm_gpu = true;
            }
            "--model-arch" => {
                model_arch = take_opt_value(args, &mut i, "--model-arch", inline)?.to_string();
            }
            "--sched" => {
                sched_raw = take_opt_value(args, &mut i, "--sched", inline)?.to_string();
            }
            "--backing-format" => {
                backing_raw = take_opt_value(args, &mut i, "--backing-format", inline)?.to_string();
            }
            "--cache-mode" => {
                cache_mode = take_opt_value(args, &mut i, "--cache-mode", inline)?.to_string();
            }
            "--prompt" => {
                prompt = Some(take_opt_value(args, &mut i, "--prompt", inline)?.to_string());
            }
            "--prompt-file" => {
                prompt_file = Some(PathBuf::from(take_opt_value(
                    args,
                    &mut i,
                    "--prompt-file",
                    inline,
                )?));
            }
            "--max-new-tokens" => {
                let raw = take_opt_value(args, &mut i, "--max-new-tokens", inline)?;
                max_new_tokens = parse_usize_arg(raw, "--max-new-tokens")?;
            }
            "--block-size" => {
                let raw = take_opt_value(args, &mut i, "--block-size", inline)?;
                block_size = parse_usize_arg(raw, "--block-size")?;
            }
            "--recent-window" => {
                let raw = take_opt_value(args, &mut i, "--recent-window", inline)?;
                recent_window = parse_usize_arg(raw, "--recent-window")?;
            }
            "--enable-mongrel-kv-dir" => {
                mongrel.allowed_dirs.push(PathBuf::from(take_opt_value(
                    args,
                    &mut i,
                    "--enable-mongrel-kv-dir",
                    inline,
                )?));
            }
            "--mongrel-kv-page" => {
                mongrel.page_path = Some(PathBuf::from(take_opt_value(
                    args,
                    &mut i,
                    "--mongrel-kv-page",
                    inline,
                )?));
            }
            "--mongrel-kv-prefix-prompt" => {
                mongrel.prefix_prompt = Some(
                    take_opt_value(args, &mut i, "--mongrel-kv-prefix-prompt", inline)?.to_string(),
                );
            }
            "--mongrel-kv-pos-offset" => {
                let raw = take_opt_value(args, &mut i, "--mongrel-kv-pos-offset", inline)?;
                mongrel.pos_offset = Some(parse_u32_arg(raw, "--mongrel-kv-pos-offset")?);
            }
            "--mongrel-kv-captured-origin" => {
                let raw = take_opt_value(args, &mut i, "--mongrel-kv-captured-origin", inline)?;
                mongrel.captured_origin = Some(parse_u32_arg(raw, "--mongrel-kv-captured-origin")?);
            }
            "--mongrel-kv-expected-crc32" => {
                let raw = take_opt_value(args, &mut i, "--mongrel-kv-expected-crc32", inline)?;
                mongrel.expected_crc32 = Some(parse_u32_arg(raw, "--mongrel-kv-expected-crc32")?);
            }
            "--mongrel-kv-expected-sha256" => {
                mongrel.expected_sha256 = Some(
                    take_opt_value(args, &mut i, "--mongrel-kv-expected-sha256", inline)?
                        .to_string(),
                );
            }
            "--mongrel-kv-system-prompt" => {
                mongrel.system_prompt = Some(
                    take_opt_value(args, &mut i, "--mongrel-kv-system-prompt", inline)?.to_string(),
                );
            }
            "--mongrel-kv-system-prompt-sha256" => {
                mongrel.system_prompt_sha256 = Some(
                    take_opt_value(args, &mut i, "--mongrel-kv-system-prompt-sha256", inline)?
                        .to_string(),
                );
            }
            "--mongrel-kv-base-fingerprint" => {
                mongrel.base_fingerprint = Some(
                    take_opt_value(args, &mut i, "--mongrel-kv-base-fingerprint", inline)?
                        .to_string(),
                );
            }
            "--mongrel-kv-tenant-id" => {
                mongrel.tenant_id = Some(
                    take_opt_value(args, &mut i, "--mongrel-kv-tenant-id", inline)?.to_string(),
                );
            }
            "--mongrel-kv-require-manifest" => {
                if inline.is_some() {
                    return Err(CliError::Usage(
                        "--mongrel-kv-require-manifest does not accept a value".to_string(),
                    ));
                }
                mongrel.require_manifest = true;
            }
            "--mongrel-kv-require-checksum" => {
                if inline.is_some() {
                    return Err(CliError::Usage(
                        "--mongrel-kv-require-checksum does not accept a value".to_string(),
                    ));
                }
                mongrel.require_checksum = true;
            }
            "--mongrel-kv-require-system-prompt-sha256" => {
                if inline.is_some() {
                    return Err(CliError::Usage(
                        "--mongrel-kv-require-system-prompt-sha256 does not accept a value"
                            .to_string(),
                    ));
                }
                mongrel.require_system_prompt_sha256 = true;
            }
            "--mongrel-kv-expected-base-fingerprint" => {
                mongrel.expected_base_fingerprint = Some(
                    take_opt_value(
                        args,
                        &mut i,
                        "--mongrel-kv-expected-base-fingerprint",
                        inline,
                    )?
                    .to_string(),
                );
            }
            "--mongrel-kv-expected-model-fingerprint" => {
                mongrel.expected_model_fingerprint = Some(
                    take_opt_value(
                        args,
                        &mut i,
                        "--mongrel-kv-expected-model-fingerprint",
                        inline,
                    )?
                    .to_string(),
                );
            }
            "--mongrel-kv-expected-tokenizer-fingerprint" => {
                mongrel.expected_tokenizer_fingerprint = Some(
                    take_opt_value(
                        args,
                        &mut i,
                        "--mongrel-kv-expected-tokenizer-fingerprint",
                        inline,
                    )?
                    .to_string(),
                );
            }
            "--mongrel-kv-expected-adapter-fingerprint" => {
                mongrel.expected_adapter_fingerprint = Some(
                    take_opt_value(
                        args,
                        &mut i,
                        "--mongrel-kv-expected-adapter-fingerprint",
                        inline,
                    )?
                    .to_string(),
                );
            }
            "--mongrel-kv-require-folded-rv" => {
                if inline.is_some() {
                    return Err(CliError::Usage(
                        "--mongrel-kv-require-folded-rv does not accept a value".to_string(),
                    ));
                }
                mongrel.require_folded_rv = true;
            }
            "--mongrel-kv-require-unfolded-rv" => {
                if inline.is_some() {
                    return Err(CliError::Usage(
                        "--mongrel-kv-require-unfolded-rv does not accept a value".to_string(),
                    ));
                }
                mongrel.require_unfolded_rv = true;
            }
            "--mongrel-kv-hmac-key-file" => {
                mongrel.hmac_key_file = Some(PathBuf::from(take_opt_value(
                    args,
                    &mut i,
                    "--mongrel-kv-hmac-key-file",
                    inline,
                )?));
            }
            "--mongrel-kv-rope-base" => {
                let raw = take_opt_value(args, &mut i, "--mongrel-kv-rope-base", inline)?;
                mongrel.rope_base = Some(parse_f64_arg(raw, "--mongrel-kv-rope-base")?);
            }
            "--mongrel-kv-rope-dim" => {
                let raw = take_opt_value(args, &mut i, "--mongrel-kv-rope-dim", inline)?;
                mongrel.rope_dim = Some(parse_u32_arg(raw, "--mongrel-kv-rope-dim")?);
            }
            "--mongrel-kv-rope-style" => {
                mongrel.rope_style = Some(
                    take_opt_value(args, &mut i, "--mongrel-kv-rope-style", inline)?.to_string(),
                );
            }
            "--mongrel-kv-strict-disk-reverify" => {
                if inline.is_some() {
                    return Err(CliError::Usage(
                        "--mongrel-kv-strict-disk-reverify does not accept a value".to_string(),
                    ));
                }
                mongrel.strict_disk_reverify = true;
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unexpected argument for `lux gguf-run`: '{other}'"
                )));
            }
        }
        i += 1;
    }

    // Safety guard MUST execute before any model/GGUF/MongrelKV loading.
    let dev = guard_device(&device, confirm_gpu)?;

    let mongrel_state = build_mongrel_state(&mongrel, gguf.as_deref())?;

    let (sched, sched_name) = parse_sched_arg(&sched_raw)?;
    let backing_lower = backing_raw.trim().to_ascii_lowercase();
    let backing_fmt = BackingFormat::parse(&backing_lower).map_err(|_| {
        CliError::Usage(format!(
            "unsupported --backing-format '{backing_raw}'; expected one of: k8v4, bf16, k8, k4, f32, none"
        ))
    })?;

    if block_size == 0 {
        return Err(CliError::Usage("--block-size must be >= 1".to_string()));
    }

    let prompt_text = if let Some(pf) = &prompt_file {
        fs::read_to_string(pf).map_err(|e| {
            CliError::Runtime(format!(
                "failed to read --prompt-file '{}': {e}",
                pf.display()
            ))
        })?
    } else {
        prompt.unwrap_or_else(|| "Hello Lux v1.0".to_string())
    };
    if prompt_text.is_empty() {
        return Err(CliError::Usage("prompt text must be non-empty".to_string()));
    }

    let gguf_meta = if let Some(gp) = &gguf {
        let idx = read_sharded_gguf_index(Path::new(gp), true, false).map_err(|e| {
            CliError::Runtime(format!("failed to open --gguf '{}': {e}", gp.display()))
        })?;
        Some((
            idx.primary_path.display().to_string(),
            idx.primary_header.architecture().to_string(),
            idx.total_tensors,
            idx.shards.len(),
        ))
    } else {
        None
    };

    // Deterministic pure-Rust CPU Transformer
    let vocab_size = 256usize;
    let weights = match model_arch.trim().to_ascii_lowercase().as_str() {
        "qwen35-hybrid" | "qwen35" => {
            TransformerWeights::synthetic_qwen35_hybrid(vocab_size, 4, 32, 64, 4, 2, 8, 8, 1337)
        }
        "qwen25-dense" | "qwen25" => {
            TransformerWeights::synthetic_qwen25_dense(vocab_size, 24, 64, 128, 2, 2, 32, 1337)
        }
        "sparse-global-swa" | "sparse-swa" => TransformerWeights::synthetic_sparse_global_swa(
            vocab_size,
            24,
            64,
            128,
            2,
            2,
            32,
            &[5, 11, 17, 23],
            512,
            1337,
        ),
        other => {
            return Err(CliError::Usage(format!(
                "unsupported --model-arch '{other}'; expected 'qwen35-hybrid', 'qwen25-dense', or 'sparse-global-swa'"
            )));
        }
    };
    let head_dim = weights.profile.head_dim;
    let model_name = weights.profile.name.clone();
    let kv_layers_u64: Vec<u64> = weights
        .profile
        .kv_source_layers
        .iter()
        .map(|&lid| lid as u64)
        .collect();

    let sched_groups = SemigroupCompactor::select_schedule_groups(
        None,
        matches!(sched, Sched::C3),
        matches!(sched, Sched::B),
        matches!(sched, Sched::A),
        sched,
        weights.profile.num_hidden_layers as u64,
        &kv_layers_u64,
    )
    .map_err(|e| CliError::Runtime(format!("schedule selection failed: {e}")))?;

    let compact_group = sched_groups
        .first()
        .map(|&(_, g)| g as usize)
        .unwrap_or(1)
        .max(1);

    let cache_mode_lower = cache_mode.trim().to_ascii_lowercase();
    let (runtime_cfg, canonical_cache_mode) = match cache_mode_lower.as_str() {
        "ragged" => {
            let rag = RaggedConfig {
                block_size,
                sink_tokens: 4,
                recent_window_tokens: recent_window,
                backing_format: backing_fmt,
                backing_quant_group_size: head_dim,
                compact_group,
                ..RaggedConfig::default()
            };
            let mut cfg = RuntimeConfig::ragged(rag);
            cfg.prefill_chunk_size = 16;
            (cfg, "ragged")
        }
        "photon" | "photon-semigroup" | "photon_semigroup" => {
            let ps = PhotonSemigroupConfig {
                block_size,
                parent_group: compact_group.max(2),
                sink_tokens: 4,
                recent_window,
                ..PhotonSemigroupConfig::default()
            };
            let mut cfg = RuntimeConfig::photon_semigroup(ps);
            cfg.prefill_chunk_size = 16;
            (cfg, "photon_semigroup")
        }
        other => {
            return Err(CliError::Usage(format!(
                "unsupported --cache-mode '{other}'; expected 'ragged' or 'photon'"
            )));
        }
    };

    let prompt_ids = encode_prompt_bytes(&prompt_text, vocab_size);
    let runtime = LuxRuntime::new(weights, runtime_cfg);
    let t0 = Instant::now();
    let (res, mongrel_report): (_, Option<(HydrationReport, String)>) =
        if let Some((cfg, Some(req))) = mongrel_state {
            let verified = load_page(&req, &cfg).map_err(|e| CliError::Runtime(e.to_string()))?;
            let page_sha256 = verified.page_sha256.clone();
            let prefix_ids = match &mongrel.prefix_prompt {
                Some(pfx) => encode_prompt_bytes(pfx, vocab_size),
                None => Vec::new(),
            };
            let (gen_res, report) = runtime
                .generate_greedy_with_prefilled_and_mongrel_kv(
                    &prefix_ids,
                    &prompt_ids,
                    max_new_tokens,
                    &verified,
                )
                .map_err(|e| CliError::Runtime(format!("mongrel_kv inference failed: {e}")))?;
            (gen_res, Some((report, page_sha256)))
        } else {
            let gen_res = runtime
                .generate_greedy(&prompt_ids, max_new_tokens)
                .map_err(|e| CliError::Runtime(format!("inference failed: {e}")))?;
            (gen_res, None)
        };
    let elapsed_ms = round_f64(t0.elapsed().as_secs_f64() * 1000.0, 3);

    let mut fields: Vec<(String, Json)> = vec![
        ("version".to_string(), Json::str(LUX_VERSION)),
        ("device".to_string(), Json::str(dev)),
        ("model".to_string(), Json::str(model_name)),
        (
            "gguf".to_string(),
            match &gguf_meta {
                Some((p, _, _, _)) => Json::str(p.clone()),
                None => Json::Null,
            },
        ),
        (
            "gguf_architecture".to_string(),
            match &gguf_meta {
                Some((_, arch, _, _)) => Json::str(arch.clone()),
                None => Json::Null,
            },
        ),
        (
            "gguf_tensor_count".to_string(),
            match &gguf_meta {
                Some((_, _, tc, _)) => Json::Uint(*tc),
                None => Json::Null,
            },
        ),
        (
            "gguf_shard_count".to_string(),
            match &gguf_meta {
                Some((_, _, _, sc)) => Json::Uint(*sc as u64),
                None => Json::Null,
            },
        ),
        ("cache_mode".to_string(), Json::str(canonical_cache_mode)),
        ("sched".to_string(), Json::str(sched_name)),
        (
            "sched_groups".to_string(),
            Json::array(
                sched_groups
                    .into_iter()
                    .map(|(lid, g)| Json::array([Json::Uint(lid), Json::Uint(g)])),
            ),
        ),
        ("backing_format".to_string(), Json::str(backing_lower)),
        ("prompt".to_string(), Json::str(prompt_text)),
        (
            "prompt_tokens".to_string(),
            Json::Uint(res.prompt_len as u64),
        ),
        (
            "max_new_tokens".to_string(),
            Json::Uint(max_new_tokens as u64),
        ),
        (
            "generated_tokens".to_string(),
            Json::Uint(res.generated_tokens.len() as u64),
        ),
        (
            "generated_ids".to_string(),
            Json::array(
                res.generated_tokens
                    .iter()
                    .map(|&t| Json::Uint(u64::from(t))),
            ),
        ),
        (
            "forward_passes".to_string(),
            Json::Uint(res.forward_passes as u64),
        ),
        (
            "prefill_chunks".to_string(),
            Json::Uint(res.prefill_chunks as u64),
        ),
        ("elapsed_ms".to_string(), Json::Float(elapsed_ms)),
    ];
    if let Some((report, page_sha256)) = mongrel_report {
        fields.push((
            "mongrel_kv".to_string(),
            Json::object([
                ("format", Json::str(report.format.as_str())),
                ("n_tokens", Json::Uint(u64::from(report.n_tokens))),
                ("pos_offset", Json::Uint(u64::from(report.pos_offset))),
                (
                    "attn_layers",
                    Json::array(report.attn_layers.iter().map(|&l| Json::Uint(l as u64))),
                ),
                (
                    "skipped_swa_layers",
                    Json::array(
                        report
                            .skipped_swa_layers
                            .iter()
                            .map(|&l| Json::Uint(l as u64)),
                    ),
                ),
                (
                    "deltanet_layers",
                    Json::array(report.deltanet_layers.iter().map(|&l| Json::Uint(l as u64))),
                ),
                ("isolation_salt", Json::str(report.isolation_salt)),
                ("page_sha256", Json::str(page_sha256)),
            ]),
        ));
    }
    let doc = Json::Object(fields);

    Ok(CliOutput {
        stdout: doc.to_pretty_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_guard_blocks_cuda_without_confirm() {
        let err = guard_device("cuda", false).expect_err("cuda without confirm must fail");
        assert!(matches!(err, CliError::GpuSafetyGuard(_)));
        assert!(err.to_string().contains("--confirm-gpu"));

        let err_idx = guard_device("CUDA:1", false).expect_err("CUDA:1 without confirm must fail");
        assert!(matches!(err_idx, CliError::GpuSafetyGuard(_)));
    }

    #[test]
    fn gpu_guard_allows_cpu_default() {
        assert_eq!(guard_device("cpu", false).unwrap(), "cpu");
        assert_eq!(guard_device("CPU", false).unwrap(), "cpu");
    }
}
