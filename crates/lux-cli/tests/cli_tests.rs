//! End-to-end integration tests invoking the compiled `lux` CLI binary via `std::process::Command`.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use lux_model::gguf_codec::{
    read_photon_sidecar_tensors, write_gguf_v3, GgufValue, GgufWriteTensor, GGML_TYPE_F32,
    GGUF_DEFAULT_ALIGNMENT,
};
use lux_model::mongrelkv::codec::security::{
    compute_combined_page_checksum, parse_manifest_json, sha256_bytes, sha256_hex,
    BASE_FINGERPRINT_FILENAME, BASE_FINGERPRINT_SCHEMA_V2,
};
use lux_model::mongrelkv::codec::{
    encode_mkkv_v2_with_options, quantize_f32_to_f16_bytes, quantize_mkkv_tensor, HybridEnvelope,
    HybridFamily, HybridRecurrentQuant, KvQuantKind, MkkvLayer, MkkvPage, MongrelKvScope,
    Qwen4GdnState, Qwen4Header, Qwen4KvType, Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage,
    MHSP_KV_TYPE_F16, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN, MHSP_PRESENCE_KV,
};
use lux_model::profile::{parse_json, JsonValue};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("lux_cli_test_{label}_{pid}_{id}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn lux_bin() -> &'static str {
    env!("CARGO_BIN_EXE_lux")
}

fn run_lux(args: &[&str]) -> Output {
    Command::new(lux_bin())
        .args(args)
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .output()
        .expect("failed to execute lux binary")
}

fn parse_stdout_json(out: &Output) -> JsonValue {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "expected exit 0, got {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    parse_json(&stdout).unwrap_or_else(|e| {
        panic!("stdout is not valid JSON ({e}):\n{stdout}");
    })
}

fn write_sample_gguf(
    path: &Path,
    arch: &str,
    extra_meta: &[(String, GgufValue)],
    tensor_names: &[&str],
) {
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".to_string(),
        GgufValue::String(arch.to_string()),
    );
    meta.insert(
        "general.alignment".to_string(),
        GgufValue::Uint64(GGUF_DEFAULT_ALIGNMENT),
    );
    for (k, v) in extra_meta {
        meta.insert(k.clone(), v.clone());
    }

    let raw_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dims = [4u64];
    let tensors: Vec<GgufWriteTensor<'_>> = tensor_names
        .iter()
        .map(|&name| GgufWriteTensor {
            name,
            ggml_dims: &dims,
            ggml_type: GGML_TYPE_F32,
            raw_bytes: &raw_bytes,
        })
        .collect();

    write_gguf_v3(path, &meta, &tensors, GGUF_DEFAULT_ALIGNMENT)
        .expect("write sample GGUF v3 fixture");
}

#[test]
fn cli_info_reports_version_capabilities_verified_core_and_gpu_guard() {
    let out = run_lux(&["info"]);
    let json = parse_stdout_json(&out);

    assert_eq!(json.get("binary").and_then(JsonValue::as_str), Some("lux"));
    assert_eq!(
        json.get("version").and_then(JsonValue::as_str),
        Some("v1.0.0")
    );
    assert_eq!(
        json.get("default_device").and_then(JsonValue::as_str),
        Some("cpu")
    );
    assert_eq!(
        json.get("gpu_safety_guard")
            .and_then(|g| g.get("active"))
            .and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(
        json.get("gpu_safety_guard")
            .and_then(|g| g.get("requires_flag"))
            .and_then(JsonValue::as_str),
        Some("--confirm-gpu")
    );
    let caps = json
        .get("engine_capabilities")
        .and_then(JsonValue::as_array)
        .expect("engine_capabilities array");
    assert!(caps.len() >= 6);

    let vc = json.get("verified_core").expect("verified_core object");
    assert_eq!(
        vc.get("crate").and_then(JsonValue::as_str),
        Some("lux-verified-core")
    );
    assert_eq!(vc.get("no_std").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(
        vc.get("bf16_bytes_d128").and_then(JsonValue::as_u64),
        Some(512)
    );
    assert_eq!(
        vc.get("k8v4_bytes_d128_g32").and_then(JsonValue::as_u64),
        Some(208)
    );
}

#[test]
fn cli_benchmark_cpu_runs_both_photon_semigroup_and_ragged_deterministically() {
    let out1 = run_lux(&["benchmark-cpu", "--steps", "4"]);
    let j1 = parse_stdout_json(&out1);

    assert_eq!(j1.get("device").and_then(JsonValue::as_str), Some("cpu"));
    assert_eq!(j1.get("steps").and_then(JsonValue::as_u64), Some(4));

    let ps1 = j1
        .get("photon_semigroup")
        .expect("photon_semigroup section");
    assert_eq!(
        ps1.get("cache_engine").and_then(JsonValue::as_str),
        Some("PhotonSemigroup")
    );
    assert_eq!(
        ps1.get("generated_tokens").and_then(JsonValue::as_u64),
        Some(4)
    );
    let ps_ids1 = ps1
        .get("generated_ids")
        .and_then(JsonValue::as_array)
        .expect("ps generated_ids");
    assert_eq!(ps_ids1.len(), 4);

    let rag1 = j1.get("ragged").expect("ragged section");
    assert_eq!(
        rag1.get("cache_engine").and_then(JsonValue::as_str),
        Some("Ragged")
    );
    assert_eq!(
        rag1.get("backing_format").and_then(JsonValue::as_str),
        Some("k8v4")
    );
    assert_eq!(
        rag1.get("generated_tokens").and_then(JsonValue::as_u64),
        Some(4)
    );
    let rag_ids1 = rag1
        .get("generated_ids")
        .and_then(JsonValue::as_array)
        .expect("ragged generated_ids");
    assert_eq!(rag_ids1.len(), 4);

    // Determinism check: second invocation yields bit-identical token IDs.
    let out2 = run_lux(&["benchmark-cpu", "--steps=4"]);
    let j2 = parse_stdout_json(&out2);
    assert_eq!(
        j2.get("photon_semigroup")
            .and_then(|p| p.get("generated_ids")),
        Some(&JsonValue::Array(ps_ids1.to_vec()))
    );
    assert_eq!(
        j2.get("ragged").and_then(|r| r.get("generated_ids")),
        Some(&JsonValue::Array(rag_ids1.to_vec()))
    );
}

#[test]
fn cli_gguf_view_resolves_single_and_sharded_gguf_and_writes_manifest() {
    let tmp = TempDirGuard::new("gguf_view");
    let shard1 = tmp.path().join("mini-00001-of-00002.gguf");
    let shard2 = tmp.path().join("mini-00002-of-00002.gguf");
    let manifest_path = tmp.path().join("out/manifest.json");

    write_sample_gguf(
        &shard1,
        "qwen35",
        &[
            ("split.no".to_string(), GgufValue::Uint16(0)),
            ("split.count".to_string(), GgufValue::Uint16(2)),
            ("split.tensors.count".to_string(), GgufValue::Uint64(3)),
        ],
        &["blk.0.attn_q.weight", "blk.0.attn_k.weight"],
    );
    write_sample_gguf(
        &shard2,
        "qwen35",
        &[
            ("split.no".to_string(), GgufValue::Uint16(1)),
            ("split.count".to_string(), GgufValue::Uint16(2)),
            ("split.tensors.count".to_string(), GgufValue::Uint64(3)),
        ],
        &["blk.0.attn_v.weight"],
    );

    let expected_bytes =
        fs::metadata(&shard1).unwrap().len() + fs::metadata(&shard2).unwrap().len();

    let shard2_str = shard2.to_str().unwrap();
    let manifest_str = manifest_path.to_str().unwrap();
    let out = run_lux(&[
        "gguf-view",
        "--gguf",
        shard2_str,
        "--manifest-out",
        manifest_str,
    ]);
    let json = parse_stdout_json(&out);

    assert_eq!(
        json.get("architecture").and_then(JsonValue::as_str),
        Some("qwen35")
    );
    assert_eq!(
        json.get("is_sharded").and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(json.get("split_count").and_then(JsonValue::as_u64), Some(2));
    assert_eq!(json.get("shard_count").and_then(JsonValue::as_u64), Some(2));
    assert_eq!(
        json.get("shards_complete").and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(
        json.get("tensor_count").and_then(JsonValue::as_u64),
        Some(3)
    );
    assert_eq!(
        json.get("total_bytes").and_then(JsonValue::as_u64),
        Some(expected_bytes)
    );

    assert!(manifest_path.exists(), "manifest JSON file must be written");
    let manifest_raw = fs::read_to_string(&manifest_path).expect("read manifest");
    let manifest_json = parse_json(&manifest_raw).expect("manifest must be valid JSON");
    assert_eq!(
        manifest_json
            .get("tensor_count")
            .and_then(JsonValue::as_u64),
        Some(3)
    );
    let tensors = manifest_json
        .get("tensors")
        .and_then(JsonValue::as_array)
        .expect("manifest tensors array");
    assert_eq!(tensors.len(), 3);
}

#[test]
fn cli_gguf_convert_writes_sidecar_and_enforces_force_fresh_guard() {
    let tmp = TempDirGuard::new("gguf_convert");
    let base_gguf = tmp.path().join("base.gguf");
    let sidecar_out = tmp.path().join("base.photon-r.gguf");

    write_sample_gguf(&base_gguf, "qwen2", &[], &["token_embd.weight"]);

    let base_str = base_gguf.to_str().unwrap();
    let out_str = sidecar_out.to_str().unwrap();

    // 1. Fresh write succeeds.
    let first = run_lux(&[
        "gguf-convert",
        "--gguf",
        base_str,
        "--mode",
        "sidecar",
        "--out",
        out_str,
    ]);
    let j1 = parse_stdout_json(&first);
    assert_eq!(j1.get("mode").and_then(JsonValue::as_str), Some("sidecar"));
    assert_eq!(
        j1.get("overwrote_existing").and_then(JsonValue::as_bool),
        Some(false)
    );
    assert_eq!(
        j1.get("force_fresh").and_then(JsonValue::as_bool),
        Some(false)
    );
    assert!(sidecar_out.exists());

    let (hdr, tensors) =
        read_photon_sidecar_tensors(&sidecar_out).expect("written sidecar must decode cleanly");
    assert!(hdr.has_embedded_photon());
    assert_eq!(tensors.len(), 2);

    // 2. Second write WITHOUT --force-fresh MUST fail and not silently overwrite.
    let blocked = run_lux(&[
        "gguf-convert",
        "--gguf",
        base_str,
        "--mode",
        "sidecar",
        "--out",
        out_str,
    ]);
    assert!(
        !blocked.status.success(),
        "second convert without --force-fresh must exit non-zero"
    );
    let err_txt = String::from_utf8_lossy(&blocked.stderr);
    assert!(
        err_txt.contains("force_fresh") || err_txt.contains("overwrite"),
        "expected force_fresh overwrite guard error, got: {err_txt}"
    );

    // 3. Third write WITH --force-fresh MUST succeed.
    let forced = run_lux(&[
        "gguf-convert",
        "--gguf",
        base_str,
        "--mode",
        "sidecar",
        "--out",
        out_str,
        "--force-fresh",
    ]);
    let j3 = parse_stdout_json(&forced);
    assert_eq!(
        j3.get("overwrote_existing").and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(
        j3.get("force_fresh").and_then(JsonValue::as_bool),
        Some(true)
    );
    let (_hdr2, tensors2) =
        read_photon_sidecar_tensors(&sidecar_out).expect("overwritten sidecar must decode cleanly");
    assert_eq!(tensors2.len(), 2);
}

#[test]
fn cli_giant_plan_supports_deepseek_qwen38_and_inkling2() {
    let out_ds = run_lux(&[
        "giant-plan",
        "--model",
        "deepseek-v41",
        "--vram-gb",
        "16",
        "--ram-gb",
        "64",
    ]);
    let j_ds = parse_stdout_json(&out_ds);
    assert_eq!(
        j_ds.get("model_name").and_then(JsonValue::as_str),
        Some("DeepSeek-V4.1-Flash-1017")
    );
    assert_eq!(
        j_ds.get("kv_format").and_then(JsonValue::as_str),
        Some("k8v4")
    );
    assert_eq!(
        j_ds.get("recommended_max_context")
            .and_then(JsonValue::as_u64),
        Some(1_048_576)
    );
    assert_eq!(
        j_ds.get("total_routed_experts").and_then(JsonValue::as_u64),
        Some(40 * 384)
    );
    assert!(
        j_ds.get("vram_hot_expert_slots")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            > 0
    );

    let out_q38 = run_lux(&[
        "giant-plan",
        "--model",
        "qwen38-fn",
        "--vram-gb",
        "16",
        "--ram-gb",
        "64",
    ]);
    let j_q38 = parse_stdout_json(&out_q38);
    assert_eq!(
        j_q38.get("model_name").and_then(JsonValue::as_str),
        Some("Qwen/Qwen3.8-Flash-Next")
    );

    let out_ink = run_lux(&[
        "giant-plan",
        "--model",
        "inkling2-mini",
        "--vram-gb",
        "16",
        "--ram-gb",
        "64",
    ]);
    let j_ink = parse_stdout_json(&out_ink);
    assert_eq!(
        j_ink.get("model_name").and_then(JsonValue::as_str),
        Some("thinkingmachines/Inkling-2-Mini")
    );
}

#[test]
fn cli_gguf_run_cpu_mode_and_cuda_safety_guard() {
    // 1. CPU mode with --sched c3 --backing-format k8v4
    let out_cpu = run_lux(&[
        "gguf-run",
        "--device",
        "cpu",
        "--sched",
        "c3",
        "--backing-format",
        "k8v4",
        "--prompt",
        "Lux v1.0 deterministic inference test",
        "--max-new-tokens",
        "5",
    ]);
    let j_cpu = parse_stdout_json(&out_cpu);
    assert_eq!(j_cpu.get("device").and_then(JsonValue::as_str), Some("cpu"));
    assert_eq!(j_cpu.get("sched").and_then(JsonValue::as_str), Some("c3"));
    assert_eq!(
        j_cpu.get("backing_format").and_then(JsonValue::as_str),
        Some("k8v4")
    );
    assert_eq!(
        j_cpu.get("generated_tokens").and_then(JsonValue::as_u64),
        Some(5)
    );
    let ids = j_cpu
        .get("generated_ids")
        .and_then(JsonValue::as_array)
        .expect("generated_ids array");
    assert_eq!(ids.len(), 5);

    // 2. Default device (CPU) with --sched a --backing-format bf16 and an optional GGUF file
    let tmp = TempDirGuard::new("gguf_run");
    let gguf_file = tmp.path().join("dummy.gguf");
    write_sample_gguf(&gguf_file, "qwen35", &[], &["blk.0.attn_q.weight"]);
    let out_bf16 = run_lux(&[
        "gguf-run",
        "--gguf",
        gguf_file.to_str().unwrap(),
        "--sched",
        "a",
        "--backing-format",
        "bf16",
        "--prompt",
        "hello",
        "--max-new-tokens",
        "3",
    ]);
    let j_bf16 = parse_stdout_json(&out_bf16);
    assert_eq!(
        j_bf16.get("device").and_then(JsonValue::as_str),
        Some("cpu")
    );
    assert_eq!(
        j_bf16.get("gguf_architecture").and_then(JsonValue::as_str),
        Some("qwen35")
    );
    assert_eq!(
        j_bf16.get("generated_tokens").and_then(JsonValue::as_u64),
        Some(3)
    );

    // 3. Passing --device cuda WITHOUT --confirm-gpu MUST exit non-zero with safety error!
    let blocked_cuda = run_lux(&[
        "gguf-run",
        "--device",
        "cuda",
        "--prompt",
        "should be blocked",
        "--max-new-tokens",
        "2",
    ]);
    assert!(
        !blocked_cuda.status.success(),
        "gguf-run --device cuda without --confirm-gpu MUST exit non-zero"
    );
    let stderr_cuda = String::from_utf8_lossy(&blocked_cuda.stderr);
    assert!(
        stderr_cuda.contains("safety guard") && stderr_cuda.contains("--confirm-gpu"),
        "expected clear GPU safety guard message on stderr, got: {stderr_cuda}"
    );

    // 4. Passing --device cuda:0 WITHOUT --confirm-gpu MUST also exit non-zero!
    let blocked_cuda0 = run_lux(&["gguf-run", "--device", "cuda:0", "--max-new-tokens", "2"]);
    assert!(
        !blocked_cuda0.status.success(),
        "gguf-run --device cuda:0 without --confirm-gpu MUST exit non-zero"
    );

    // 5. Sched B + photon cache mode on CPU succeeds cleanly.
    let out_b = run_lux(&[
        "gguf-run",
        "--sched",
        "b",
        "--backing-format",
        "k8v4",
        "--cache-mode",
        "photon",
        "--prompt",
        "sched b check",
        "--max-new-tokens",
        "4",
    ]);
    let j_b = parse_stdout_json(&out_b);
    assert_eq!(j_b.get("sched").and_then(JsonValue::as_str), Some("b"));
    assert_eq!(
        j_b.get("cache_mode").and_then(JsonValue::as_str),
        Some("photon_semigroup")
    );
    assert_eq!(
        j_b.get("generated_tokens").and_then(JsonValue::as_u64),
        Some(4)
    );
}

#[test]
fn cli_gguf_view_single_file_and_sidecar() {
    let tmp = TempDirGuard::new("gguf_view_single");
    let single = tmp.path().join("single.gguf");
    let sidecar = tmp.path().join("single.photon-r.gguf");
    write_sample_gguf(&single, "llama", &[], &["tok.weight", "out.weight"]);

    let conv = run_lux(&[
        "gguf-convert",
        "--gguf",
        single.to_str().unwrap(),
        "--mode",
        "sidecar",
        "--out",
        sidecar.to_str().unwrap(),
    ]);
    let _ = parse_stdout_json(&conv);

    let view = run_lux(&[
        "gguf-view",
        "--gguf",
        single.to_str().unwrap(),
        "--sidecar",
        sidecar.to_str().unwrap(),
    ]);
    let j = parse_stdout_json(&view);
    assert_eq!(
        j.get("is_sharded").and_then(JsonValue::as_bool),
        Some(false)
    );
    assert_eq!(j.get("shard_count").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(j.get("tensor_count").and_then(JsonValue::as_u64), Some(2));
    assert_eq!(
        j.get("sidecar_photon_tensors").and_then(JsonValue::as_u64),
        Some(2)
    );
}

fn build_cli_mkkv_v2_blob(n_tokens: u32) -> Vec<u8> {
    let elems = (n_tokens as usize) * 2 * 32;
    let layers = MongrelKvScope::Fa5To23GlobalOnly
        .layer_ids()
        .iter()
        .map(|&lid| {
            let q = if lid == 23 {
                KvQuantKind::Int8Group32
            } else {
                KvQuantKind::Int4Group32
            };
            let (kd, ks) = quantize_mkkv_tensor(&vec![0.15f32; elems], q).unwrap();
            let (vd, vs) = quantize_mkkv_tensor(&vec![-0.1f32; elems], q).unwrap();
            MkkvLayer {
                layer_id: lid,
                head_dim: 32,
                is_global: true,
                quant: Some(q),
                k_data: kd,
                v_data: vd,
                k_scales_f16: ks,
                v_scales_f16: vs,
            }
        })
        .collect();
    encode_mkkv_v2_with_options(
        &MkkvPage {
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Int4Group32,
            group_size: 0,
            n_tokens,
            n_kv_heads: 2,
            is_mixed_v2: true,
            layers,
        },
        false,
    )
    .unwrap()
}

fn build_cli_mhsp_v2_blob(n_pos: u32) -> Vec<u8> {
    let conv_dim = 2 * 2 * 8 + 4 * 8;
    let mut layers = Vec::new();
    for lid in 0u16..3 {
        layers.push(Qwen4LayerState {
            row: Qwen4LayerRow {
                layer_id: lid,
                layer_type: MHSP_LAYER_TYPE_GDN,
                presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            },
            gdn: Some(Qwen4GdnState {
                conv_state: Some(vec![0.05f32; 3 * conv_dim]),
                state: Some(vec![0.02f32; 4 * 8 * 8]),
            }),
            k_bytes: None,
            v_bytes: None,
            indexer: None,
        });
    }
    layers.push(Qwen4LayerState {
        row: Qwen4LayerRow {
            layer_id: 3,
            layer_type: MHSP_LAYER_TYPE_QSA,
            presence: MHSP_PRESENCE_KV,
            pool_stride: 1,
            n_pool: n_pos,
            reserved: 0,
        },
        gdn: None,
        k_bytes: Some(
            quantize_f32_to_f16_bytes(&vec![0.1f32; (n_pos as usize) * 2 * 8], "k").unwrap(),
        ),
        v_bytes: Some(
            quantize_f32_to_f16_bytes(&vec![-0.1f32; (n_pos as usize) * 2 * 8], "v").unwrap(),
        ),
        indexer: None,
    });
    let tok_hist: Vec<i32> = (1..=n_pos as i32).collect();
    let tok_bytes: Vec<u8> = tok_hist.iter().flat_map(|t| t.to_le_bytes()).collect();
    Qwen4StatePage {
        envelope: HybridEnvelope::new_with_quant(
            HybridFamily::Qwen4,
            n_pos,
            2048,
            [0x11; 32],
            [0x22; 32],
            [0x33; 32],
            sha256_bytes(&tok_bytes),
            HybridRecurrentQuant::Int8Group32,
        ),
        header: Qwen4Header {
            hidden: 32,
            n_layers: 4,
            n_qsa: 1,
            n_gdn: 3,
            n_kv_heads: 2,
            head_dim: 8,
            idx_hd: 0,
            idx_kpool: 0,
            ple_index: 0,
            hc: 1,
            gdn_nk: 2,
            gdn_nv: 4,
            gdn_dk: 8,
            gdn_dv: 8,
            gdn_dconv: 4,
            ple_conv_k: 1,
            ple_ngram: 1,
            vocab: 256,
            kv_type: Qwen4KvType::from_u8(MHSP_KV_TYPE_F16).unwrap(),
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        },
        tok_hist,
        ple_conv: Vec::new(),
        layers,
        last_h_nextn: vec![0.0f32; 32],
    }
    .encode_with_quant(HybridRecurrentQuant::Int8Group32)
    .unwrap()
}

#[test]
fn cli_gguf_run_mongrelkv_mhsp_mkkv_and_security_guards() {
    let tmp = TempDirGuard::new("mongrelkv_cli");
    let pages_dir = tmp.path().join("pages");
    let model_dir = tmp.path().join("model");
    fs::create_dir_all(&pages_dir).unwrap();
    fs::create_dir_all(&model_dir).unwrap();

    let gguf_file = model_dir.join("qwen35.gguf");
    write_sample_gguf(&gguf_file, "qwen35", &[], &["blk.0.attn_q.weight"]);

    // Write local model mindfall_base_fingerprint.json + signed MHSP v2 page + 0600 HMAC key.
    let vo_fp = "a".repeat(64);
    fs::write(
        model_dir.join(BASE_FINGERPRINT_FILENAME),
        format!(
            "{{\"schema\":\"{BASE_FINGERPRINT_SCHEMA_V2}\",\"vo_basis_sha256\":\"{vo_fp}\",\"is_oscar_rv_folded\":true}}"
        ),
    )
    .unwrap();

    let mhsp_blob = build_cli_mhsp_v2_blob(4);
    let mhsp_path = pages_dir.join("state.mhsp");
    let raw_bytes = b"hybrid state doc";
    let sys_prompt = "Lux CLI system";
    let hmac_hex = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    let hmac_key: Vec<u8> = (0..hmac_hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hmac_hex[i..i + 2], 16).unwrap())
        .collect();
    let content_hash = sha256_hex(raw_bytes);
    let checksum = compute_combined_page_checksum(raw_bytes, Some(&mhsp_blob));
    let sys_sha = sha256_hex(sys_prompt.as_bytes());
    let unsigned_json = format!(
        "{{\
            \"memory_id\":42,\
            \"revision_id\":1,\
            \"parent_id\":null,\
            \"lineage_id\":1,\
            \"principal_scope\":[0,0],\
            \"policy_generation\":1,\
            \"transaction_generation\":1,\
            \"valid_from_ts\":0,\
            \"valid_to_ts\":0,\
            \"content_hash\":\"{content_hash}\",\
            \"source_byte_ranges\":[],\
            \"tokenizer_fingerprint\":\"{}\",\
            \"token_ids\":[1,2,3,4],\
            \"byte_token_map\":[],\
            \"embedder_fingerprint\":\"\",\
            \"representation_kind\":\"mhsp\",\
            \"model_fingerprint\":\"{}\",\
            \"adapter_fingerprint\":\"{}\",\
            \"layer_set\":[0,1,2,3],\
            \"shape\":[4,2,8],\
            \"dtype\":\"f16\",\
            \"quantization\":\"int8_g32\",\
            \"position_contract\":\"native\",\
            \"payload_reference\":\"state.mhsp\",\
            \"checksum\":\"{checksum}\",\
            \"system_prompt_sha256\":\"{sys_sha}\",\
            \"base_fingerprint\":{{\"schema\":\"{BASE_FINGERPRINT_SCHEMA_V2}\",\"vo_basis_sha256\":\"{vo_fp}\",\"is_oscar_rv_folded\":true}}\
        }}",
        "22".repeat(32),
        "11".repeat(32),
        "33".repeat(32),
    );
    let mut parsed_man = parse_manifest_json(unsigned_json.as_bytes()).unwrap();
    parsed_man.sign_hmac(&hmac_key).unwrap();
    let sig = parsed_man.manifest_hmac_hex.unwrap();
    let signed_json = format!(
        "{},\"manifest_hmac_hex\":\"{sig}\"}}",
        &unsigned_json[..unsigned_json.len() - 1]
    );
    fs::write(&mhsp_path, &mhsp_blob).unwrap();
    fs::write(pages_dir.join("state.raw"), raw_bytes).unwrap();
    fs::write(pages_dir.join("state.manifest.json"), &signed_json).unwrap();

    let key_file = tmp.path().join("hmac.key");
    fs::write(&key_file, format!("{hmac_hex}\n")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&key_file, fs::Permissions::from_mode(0o600)).unwrap();
    }

    // 1. Disabled by default: passing --mongrel-kv-page without --enable-mongrel-kv-dir fails closed.
    let disabled = run_lux(&[
        "gguf-run",
        "--mongrel-kv-page",
        mhsp_path.to_str().unwrap(),
        "--prompt",
        "query",
    ]);
    assert!(!disabled.status.success());

    // 2. Real MHSP v2 CLI run on Qwen3.5 Hybrid with signed manifest, 0600 key, and model base fp.
    for mode in ["ragged", "photon"] {
        let out = run_lux(&[
            "gguf-run",
            "--gguf",
            gguf_file.to_str().unwrap(),
            "--model-arch",
            "qwen35-hybrid",
            "--cache-mode",
            mode,
            "--enable-mongrel-kv-dir",
            pages_dir.to_str().unwrap(),
            "--mongrel-kv-page",
            "state.mhsp",
            "--mongrel-kv-require-manifest",
            "--mongrel-kv-require-checksum",
            "--mongrel-kv-require-system-prompt-sha256",
            "--mongrel-kv-system-prompt",
            sys_prompt,
            "--mongrel-kv-hmac-key-file",
            key_file.to_str().unwrap(),
            "--prompt",
            "hello",
            "--max-new-tokens",
            "4",
        ]);
        let j = parse_stdout_json(&out);
        let mk = j.get("mongrel_kv").expect("mongrel_kv section");
        assert_eq!(mk.get("format").and_then(JsonValue::as_str), Some("MHSP"));
        assert_eq!(mk.get("n_tokens").and_then(JsonValue::as_u64), Some(4));
        assert!(mk
            .get("isolation_salt")
            .and_then(JsonValue::as_str)
            .unwrap()
            .starts_with("mongrelkv:"));
        assert_eq!(
            mk.get("deltanet_layers")
                .and_then(JsonValue::as_array)
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            mk.get("attn_layers")
                .and_then(JsonValue::as_array)
                .unwrap()
                .len(),
            1
        );
    }

    // 3. Real sparse global-only MKKV v2 (fa_5_11_17_23 l23q8_restq4) CLI run with pos_offset=4
    //    RoPE rebasing and 20 untouched SWA layers.
    let mkkv_blob = build_cli_mkkv_v2_blob(4);
    fs::write(pages_dir.join("sparse.mkkv"), &mkkv_blob).unwrap();
    let out_mkkv = run_lux(&[
        "gguf-run",
        "--model-arch",
        "sparse-global-swa",
        "--cache-mode",
        "photon",
        "--enable-mongrel-kv-dir",
        pages_dir.to_str().unwrap(),
        "--mongrel-kv-page",
        "sparse.mkkv",
        "--mongrel-kv-pos-offset",
        "4",
        "--mongrel-kv-prefix-prompt",
        "abcd",
        "--prompt",
        "query",
        "--max-new-tokens",
        "3",
    ]);
    let j_mkkv = parse_stdout_json(&out_mkkv);
    let mk2 = j_mkkv.get("mongrel_kv").expect("mongrel_kv section");
    assert_eq!(mk2.get("format").and_then(JsonValue::as_str), Some("MKKV"));
    assert_eq!(mk2.get("pos_offset").and_then(JsonValue::as_u64), Some(4));
    assert_eq!(
        mk2.get("attn_layers")
            .and_then(JsonValue::as_array)
            .unwrap()
            .len(),
        4
    );
    assert_eq!(
        mk2.get("skipped_swa_layers")
            .and_then(JsonValue::as_array)
            .unwrap()
            .len(),
        20
    );

    // 4. Negative security checks: omitted system prompt on system-prompt-bound manifest,
    //    wrong system prompt, non-NeoX rope_style, orphan tenant, folded+unfolded conflict,
    //    HMAC file+env conflict, CUDA guard precedence, and POSIX 0644/symlink checks.
    assert!(!run_lux(&[
        "gguf-run",
        "--enable-mongrel-kv-dir",
        pages_dir.to_str().unwrap(),
        "--mongrel-kv-page",
        "state.mhsp",
    ])
    .status
    .success());
    assert!(!run_lux(&[
        "gguf-run",
        "--model-arch",
        "sparse-global-swa",
        "--enable-mongrel-kv-dir",
        pages_dir.to_str().unwrap(),
        "--mongrel-kv-page",
        "sparse.mkkv",
        "--mongrel-kv-rope-style",
        "norm",
    ])
    .status
    .success());
    assert!(!run_lux(&[
        "gguf-run",
        "--enable-mongrel-kv-dir",
        pages_dir.to_str().unwrap(),
        "--mongrel-kv-page",
        "state.mhsp",
        "--mongrel-kv-system-prompt",
        "WRONG",
        "--mongrel-kv-hmac-key-file",
        key_file.to_str().unwrap(),
    ])
    .status
    .success());
    assert!(!run_lux(&[
        "gguf-run",
        "--enable-mongrel-kv-dir",
        pages_dir.to_str().unwrap(),
        "--mongrel-kv-tenant-id",
        "orphan",
    ])
    .status
    .success());
    assert!(!run_lux(&[
        "gguf-run",
        "--enable-mongrel-kv-dir",
        pages_dir.to_str().unwrap(),
        "--mongrel-kv-require-folded-rv",
        "--mongrel-kv-require-unfolded-rv",
    ])
    .status
    .success());
    let both_hmac = Command::new(lux_bin())
        .args([
            "gguf-run",
            "--enable-mongrel-kv-dir",
            pages_dir.to_str().unwrap(),
            "--mongrel-kv-hmac-key-file",
            key_file.to_str().unwrap(),
        ])
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .env("MONGREL_KV_HMAC_KEY_HEX", hmac_hex)
        .output()
        .unwrap();
    assert!(!both_hmac.status.success());

    let cuda_blocked = run_lux(&[
        "gguf-run",
        "--device",
        "cuda",
        "--enable-mongrel-kv-dir",
        pages_dir.to_str().unwrap(),
        "--mongrel-kv-page",
        "state.mhsp",
    ]);
    assert!(!cuda_blocked.status.success());
    assert!(String::from_utf8_lossy(&cuda_blocked.stderr).contains("--confirm-gpu"));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let sym_page = pages_dir.join("sym.mhsp");
        std::os::unix::fs::symlink(&mhsp_path, &sym_page).unwrap();
        assert!(!run_lux(&[
            "gguf-run",
            "--enable-mongrel-kv-dir",
            pages_dir.to_str().unwrap(),
            "--mongrel-kv-page",
            "sym.mhsp",
        ])
        .status
        .success());
        let sym_dir = tmp.path().join("sym_pages");
        std::os::unix::fs::symlink(&pages_dir, &sym_dir).unwrap();
        assert!(!run_lux(&[
            "gguf-run",
            "--enable-mongrel-kv-dir",
            sym_dir.to_str().unwrap(),
            "--mongrel-kv-page",
            "sparse.mkkv",
        ])
        .status
        .success());
        fs::set_permissions(&key_file, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(!run_lux(&[
            "gguf-run",
            "--enable-mongrel-kv-dir",
            pages_dir.to_str().unwrap(),
            "--mongrel-kv-page",
            "state.mhsp",
            "--mongrel-kv-hmac-key-file",
            key_file.to_str().unwrap(),
        ])
        .status
        .success());
    }
}
