//! Comprehensive CPU parity, security, RoPE rebasing, atomic rollback, and official
//! `conformance/vectors.json` tests for Lux MongrelKV integration.
#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use lux_kv::photon_semigroup::PhotonSemigroupConfig;
use lux_kv::ragged::{BackingFormat, RaggedConfig};
use lux_model::forward::{FullAttnLayerCache, LayerAttnWeights, TransformerWeights};
use lux_model::mongrelkv::codec::security::{
    compute_combined_page_checksum, crc32_ieee, escape_standard_cache_salt, parse_manifest_json,
    sha256_bytes, sha256_hex, try_compute_prefix_cache_isolation_salt, verify_page_security,
    BaseFingerprint, MemoryPageManifest, PageSecurityPolicy, BASE_FINGERPRINT_FILENAME,
    BASE_FINGERPRINT_SCHEMA_V2,
};
use lux_model::mongrelkv::codec::{
    decode_mkkv, decode_mkkv_with_options, dequantize_hybrid_kv_to_f32,
    dequantize_mkkv_layer_with_scope_to_f32, encode_mkkv_v1, encode_mkkv_v1_with_options,
    encode_mkkv_v2_with_options, quantize_f32_to_f16_bytes, quantize_f32_to_q8_0_bytes,
    quantize_mkkv_layer_kv, quantize_mkkv_tensor, CascadeAttnLayer, CascadeHeader, CascadeKvType,
    CascadeMambaLayer, CascadeStatePage, HybridEnvelope, HybridFamily, HybridRecurrentQuant,
    KvQuantKind, MkkvLayer, MkkvPage, MongrelKvScope, PageFormat, PartialRopeDeltaTable,
    Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType, Qwen4LayerRow, Qwen4LayerState,
    Qwen4StatePage, RopeStyle, BOLT_GLOBAL_HEAD_DIM, BOLT_KV_HEADS, CHSP_KV_TYPE_F16,
    MHSP_KV_TYPE_F16, MHSP_KV_TYPE_Q8_0, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_MTP,
    MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
};
use lux_model::mongrelkv::{
    check_page_compatibility, escape_cache_salt, hydrate_cache, load_page, read_hmac_key_file,
    verify_bytes, MongrelConfig, MongrelError, MongrelRequest,
};
use lux_model::profile::ArchKind;
use lux_model::runtime::{LuxRuntime, RuntimeConfig};
use lux_model::ModelError;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(label: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("lux_mk_{label}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create scratch dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn photon_cfg() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::photon_semigroup(PhotonSemigroupConfig {
        block_size: 32,
        parent_group: 2,
        sink_tokens: 4,
        recent_window: 64,
        ..PhotonSemigroupConfig::default()
    });
    cfg.prefill_chunk_size = 16;
    cfg
}

fn ragged_cfg(backing: BackingFormat, head_dim: usize) -> RuntimeConfig {
    let mut cfg = RuntimeConfig::ragged(RaggedConfig {
        block_size: 32,
        sink_tokens: 4,
        recent_window_tokens: 64,
        backing_format: backing,
        backing_quant_group_size: head_dim,
        compact_group: 2,
        ..RaggedConfig::default()
    });
    cfg.prefill_chunk_size = 16;
    cfg
}

/// Converts Lux per-head history `[H_kv][T * D]` into canonical wire token-major `[T, H_kv, D]`.
fn lux_history_to_lhd(hist: &[Vec<f32>], seq_len: usize, head_dim: usize) -> Vec<f32> {
    let h_kv = hist.len();
    let mut out = vec![0.0f32; seq_len * h_kv * head_dim];
    for t in 0..seq_len {
        for (h, head_buf) in hist.iter().enumerate() {
            let src = t * head_dim;
            let dst = (t * h_kv + h) * head_dim;
            out[dst..dst + head_dim].copy_from_slice(&head_buf[src..src + head_dim]);
        }
    }
    out
}

/// Transposes Lux DeltaNet state `[NV, DK, DV]` to MHSP canonical `[NV, DV, DK]`.
fn lux_gdn_to_wire(state: &[f32], nv: usize, dk: usize, dv: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; nv * dv * dk];
    for h in 0..nv {
        let base = h * dk * dv;
        for iv in 0..dv {
            for ik in 0..dk {
                out[base + iv * dk + ik] = state[base + ik * dv + iv];
            }
        }
    }
    out
}

/// Extracts active conv taps `[k_sz - 1, conv_dim]` from Lux `[conv_dim, k_sz]`.
fn lux_conv_to_wire(conv: &[f32], conv_dim: usize, k_sz: usize) -> Vec<f32> {
    let hist = k_sz - 1;
    let mut out = vec![0.0f32; hist * conv_dim];
    for tap in 0..hist {
        for c in 0..conv_dim {
            out[tap * conv_dim + c] = conv[c * k_sz + (1 + tap)];
        }
    }
    out
}

fn capture_mkkv_page(
    weights: &TransformerWeights,
    doc: &[u32],
    scope: MongrelKvScope,
    quant: KvQuantKind,
    mixed_v2: bool,
) -> Vec<u8> {
    let rt = LuxRuntime::new(weights.clone(), photon_cfg());
    let mut cache = rt.new_cache(0, true).unwrap();
    rt.prefill(doc, &mut cache).unwrap();

    let n_kv = weights.profile.num_key_value_heads as u16;
    let hd = weights.profile.head_dim as u16;
    let mut layers = Vec::new();
    for &lid_u16 in scope.layer_ids() {
        let lid = usize::from(lid_u16);
        let FullAttnLayerCache::PhotonSemigroup(ps) = &cache.full_attn[&lid] else {
            unreachable!();
        };
        let hist = ps.history_kv().unwrap();
        assert_eq!(hist.positions.len(), doc.len());
        let k_lhd = lux_history_to_lhd(hist.k, doc.len(), weights.profile.head_dim);
        let v_lhd = lux_history_to_lhd(hist.v, doc.len(), weights.profile.head_dim);
        let lq = if mixed_v2 {
            if lid_u16 == 23 {
                KvQuantKind::Int8Group32
            } else {
                KvQuantKind::Int4Group32
            }
        } else {
            quant
        };
        let (kd, ks) = quantize_mkkv_tensor(&k_lhd, lq).unwrap();
        let (vd, vs) = quantize_mkkv_tensor(&v_lhd, lq).unwrap();
        layers.push(MkkvLayer {
            layer_id: lid_u16,
            head_dim: hd,
            is_global: MongrelKvScope::is_global_layer(lid_u16),
            quant: mixed_v2.then_some(lq),
            k_data: kd,
            v_data: vd,
            k_scales_f16: ks,
            v_scales_f16: vs,
        });
    }
    let page = MkkvPage {
        scope,
        quant: if mixed_v2 {
            KvQuantKind::Int4Group32
        } else {
            quant
        },
        group_size: if mixed_v2 { 0 } else { quant.group_size() },
        n_tokens: doc.len() as u32,
        n_kv_heads: n_kv,
        is_mixed_v2: mixed_v2,
        layers,
    };
    if mixed_v2 {
        encode_mkkv_v2_with_options(&page, false).unwrap()
    } else {
        encode_mkkv_v1_with_options(&page, false).unwrap()
    }
}

fn capture_mhsp_page(
    weights: &TransformerWeights,
    doc: &[u32],
    kv_q8: bool,
    rec_quant: HybridRecurrentQuant,
    reverse_layer_order: bool,
) -> (Vec<u8>, bool) {
    let rt = LuxRuntime::new(weights.clone(), photon_cfg());
    let mut cache = rt.new_cache(0, true).unwrap();
    rt.prefill(doc, &mut cache).unwrap();

    let mut found_asymmetric_gdn = false;
    let first_dn = weights
        .layers
        .iter()
        .find_map(|l| match &l.attn {
            LayerAttnWeights::DeltaNet(dn) => Some(dn.as_ref()),
            LayerAttnWeights::Full(_) => None,
        })
        .expect("qwen35 hybrid has deltanet");

    let mut layer_entries = Vec::new();
    for (lid, blk) in weights.layers.iter().enumerate() {
        match &blk.attn {
            LayerAttnWeights::DeltaNet(dn) => {
                let st = &cache.deltanet[&lid];
                let wire_state = lux_gdn_to_wire(
                    &st.recurrent_state,
                    dn.num_v_heads,
                    dn.k_head_dim,
                    dn.v_head_dim,
                );
                // Confirm the captured matrix is genuinely non-symmetric so transpose matters!
                if wire_state
                    .iter()
                    .zip(st.recurrent_state.iter())
                    .any(|(a, b)| (a - b).abs() > 1e-6)
                {
                    found_asymmetric_gdn = true;
                }
                let wire_conv = lux_conv_to_wire(&st.conv_state, st.conv_dim, st.conv_kernel_size);
                layer_entries.push(Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: lid as u16,
                        layer_type: MHSP_LAYER_TYPE_GDN,
                        presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                        pool_stride: 1,
                        n_pool: doc.len() as u32,
                        reserved: 0,
                    },
                    gdn: Some(Qwen4GdnState {
                        conv_state: Some(wire_conv),
                        state: Some(wire_state),
                    }),
                    k_bytes: None,
                    v_bytes: None,
                    indexer: None,
                });
            }
            LayerAttnWeights::Full(_) => {
                let FullAttnLayerCache::PhotonSemigroup(ps) = &cache.full_attn[&lid] else {
                    unreachable!();
                };
                let hist = ps.history_kv().unwrap();
                let k_lhd = lux_history_to_lhd(hist.k, doc.len(), weights.profile.head_dim);
                let v_lhd = lux_history_to_lhd(hist.v, doc.len(), weights.profile.head_dim);
                let (k_bytes, v_bytes) = if kv_q8 {
                    (
                        quantize_f32_to_q8_0_bytes(&k_lhd, "k").unwrap(),
                        quantize_f32_to_q8_0_bytes(&v_lhd, "v").unwrap(),
                    )
                } else {
                    (
                        quantize_f32_to_f16_bytes(&k_lhd, "k").unwrap(),
                        quantize_f32_to_f16_bytes(&v_lhd, "v").unwrap(),
                    )
                };
                layer_entries.push(Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: lid as u16,
                        layer_type: MHSP_LAYER_TYPE_QSA,
                        presence: MHSP_PRESENCE_KV,
                        pool_stride: 1,
                        n_pool: doc.len() as u32,
                        reserved: 0,
                    },
                    gdn: None,
                    k_bytes: Some(k_bytes),
                    v_bytes: Some(v_bytes),
                    indexer: None,
                });
            }
        }
    }

    if reverse_layer_order {
        layer_entries.reverse();
    }

    let n_gdn = weights
        .layers
        .iter()
        .filter(|l| matches!(l.attn, LayerAttnWeights::DeltaNet(_)))
        .count() as u32;
    let n_qsa = weights.layers.len() as u32 - n_gdn;
    let tok_hist: Vec<i32> = doc.iter().map(|&t| t as i32).collect();
    let tok_bytes: Vec<u8> = tok_hist.iter().flat_map(|t| t.to_le_bytes()).collect();
    let prefix_sha = sha256_bytes(&tok_bytes);
    let page = Qwen4StatePage {
        envelope: HybridEnvelope::new_with_quant(
            HybridFamily::Qwen4,
            doc.len() as u32,
            weights.profile.max_position_embeddings as u32,
            [0x11; 32],
            [0x22; 32],
            [0x33; 32],
            prefix_sha,
            rec_quant,
        ),
        header: Qwen4Header {
            hidden: weights.profile.hidden_size as u32,
            n_layers: weights.layers.len() as u32,
            n_qsa,
            n_gdn,
            n_kv_heads: weights.profile.num_key_value_heads as u32,
            head_dim: weights.profile.head_dim as u32,
            idx_hd: 0,
            idx_kpool: 0,
            ple_index: 0,
            hc: 1,
            gdn_nk: first_dn.num_k_heads as u32,
            gdn_nv: first_dn.num_v_heads as u32,
            gdn_dk: first_dn.k_head_dim as u32,
            gdn_dv: first_dn.v_head_dim as u32,
            gdn_dconv: first_dn.conv_kernel_size as u32,
            ple_conv_k: 1,
            ple_ngram: 1,
            vocab: weights.profile.vocab_size as u32,
            kv_type: Qwen4KvType::from_u8(if kv_q8 {
                MHSP_KV_TYPE_Q8_0
            } else {
                MHSP_KV_TYPE_F16
            })
            .unwrap(),
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        },
        tok_hist,
        ple_conv: Vec::new(),
        layers: layer_entries,
        last_h_nextn: vec![0.0f32; weights.profile.hidden_size],
    };
    (
        page.encode_with_quant(rec_quant).unwrap(),
        found_asymmetric_gdn,
    )
}

#[test]
fn sparse_global_mkkv_parity_photon_and_ragged() {
    let globals = [5usize, 11, 17, 23];
    let weights = TransformerWeights::synthetic_sparse_global_swa(
        256, 24, 64, 128, 2, 2, 32, &globals, 512, 1337,
    );
    let doc: Vec<u32> = vec![11, 22, 33, 44, 55, 66, 77, 88];
    let query: Vec<u32> = vec![99, 101, 102, 103];

    let cfg = MongrelConfig::default();
    let policy = PageSecurityPolicy::default();

    // Capture sparse global-only Fa5To23GlobalOnly ([5, 11, 17, 23], all is_global=true).
    let bf16_blob = capture_mkkv_page(
        &weights,
        &doc,
        MongrelKvScope::Fa5To23GlobalOnly,
        KvQuantKind::Bf16,
        false,
    );
    let verified_bf16 = verify_bytes(
        &bf16_blob,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();

    // Reference sparse-SWA greedy decode on PhotonSemigroup (BF16 global KV, empty SWA layers).
    let rt_ref = LuxRuntime::new(weights.clone(), photon_cfg());
    let (ref_gen, ref_rep) = rt_ref
        .generate_greedy_with_mongrel_kv(&query, 6, &verified_bf16)
        .unwrap();
    assert_eq!(ref_rep.attn_layers, vec![5, 11, 17, 23]);
    assert_eq!(ref_rep.skipped_swa_layers.len(), 20);
    assert!(ref_rep.deltanet_layers.is_empty());

    for (label, rt_cfg) in [
        ("photon", photon_cfg()),
        ("ragged_f32", ragged_cfg(BackingFormat::F32, 32)),
        ("ragged_k8v4", ragged_cfg(BackingFormat::K8V4, 32)),
    ] {
        let rt = LuxRuntime::new(weights.clone(), rt_cfg);

        // Verify SWA layers remain strictly untouched (0 tokens, zero phantom slots) after hydrate.
        let mut c_check = rt.new_cache(0, false).unwrap();
        let rep_check = hydrate_cache(&weights, &mut c_check, &verified_bf16).unwrap();
        assert_eq!(rep_check.attn_layers, vec![5, 11, 17, 23], "{label}");
        assert_eq!(rep_check.skipped_swa_layers.len(), 20, "{label}");
        for &swa_lid in &rep_check.skipped_swa_layers {
            let toks = match &c_check.full_attn[&swa_lid] {
                FullAttnLayerCache::PhotonSemigroup(ps) => ps.total_tokens(),
                FullAttnLayerCache::Ragged(rag) => rag.total_tokens(),
            };
            assert_eq!(toks, 0, "{label} SWA layer {swa_lid} must stay empty");
        }
        for &g_lid in &rep_check.attn_layers {
            let toks = match &c_check.full_attn[&g_lid] {
                FullAttnLayerCache::PhotonSemigroup(ps) => ps.total_tokens(),
                FullAttnLayerCache::Ragged(rag) => rag.total_tokens(),
            };
            assert_eq!(toks, doc.len(), "{label} global layer {g_lid} mismatch");
        }

        let (hy_gen, report) = rt
            .generate_greedy_with_mongrel_kv(&query, 6, &verified_bf16)
            .unwrap();
        assert_eq!(report.format, PageFormat::Mkkv, "{label}");
        assert_eq!(
            hy_gen.generated_tokens, ref_gen.generated_tokens,
            "{label} BF16 PhotonSemigroup vs Ragged parity mismatch"
        );

        // Int8Group32 v1, Int4Group32 v1, and mixed v2 (l23q8_restq4) all hydrate cleanly.
        for (q_label, blob) in [
            (
                "int8_v1",
                capture_mkkv_page(
                    &weights,
                    &doc,
                    MongrelKvScope::Fa5To23GlobalOnly,
                    KvQuantKind::Int8Group32,
                    false,
                ),
            ),
            (
                "int4_v1",
                capture_mkkv_page(
                    &weights,
                    &doc,
                    MongrelKvScope::Fa5To23GlobalOnly,
                    KvQuantKind::Int4Group32,
                    false,
                ),
            ),
            (
                "mixed_v2_l23q8_restq4",
                capture_mkkv_page(
                    &weights,
                    &doc,
                    MongrelKvScope::Fa5To23GlobalOnly,
                    KvQuantKind::Int4Group32,
                    true,
                ),
            ),
        ] {
            let v =
                verify_bytes(&blob, None, None, &MongrelRequest::default(), &cfg, &policy).unwrap();
            let (out, rep) = rt.generate_greedy_with_mongrel_kv(&query, 6, &v).unwrap();
            assert_eq!(rep.n_tokens, doc.len() as u32, "{label}/{q_label}");
            assert_eq!(rep.attn_layers, vec![5, 11, 17, 23], "{label}/{q_label}");
            assert_eq!(rep.skipped_swa_layers.len(), 20, "{label}/{q_label}");
            assert_eq!(out.generated_tokens.len(), 6, "{label}/{q_label}");
            if q_label == "int8_v1" {
                assert_eq!(
                    out.generated_tokens, ref_gen.generated_tokens,
                    "{label}/{q_label} greedy parity mismatch"
                );
            }
        }
    }
}

#[test]
fn sparse_global_mkkv_pos_offset_rope_rebase_both_caches() {
    let globals = [5usize, 11, 17, 23];
    let weights = TransformerWeights::synthetic_sparse_global_swa(
        256, 24, 64, 128, 2, 2, 32, &globals, 512, 1337,
    );
    let sys: Vec<u32> = vec![5, 6, 7, 8];
    let doc: Vec<u32> = vec![11, 22, 33, 44];
    let query: Vec<u32> = vec![99, 101, 102, 103];

    // Capture sparse global-only Fa5To23GlobalOnly (all is_global=true) at origin=0, then
    // hydrate at pos_offset=4 (delta_pos=+4) after sys!
    let bf16_blob = capture_mkkv_page(
        &weights,
        &doc,
        MongrelKvScope::Fa5To23GlobalOnly,
        KvQuantKind::Bf16,
        false,
    );
    let req = MongrelRequest {
        pos_offset: sys.len() as u32,
        captured_origin: Some(0),
        ..MongrelRequest::default()
    };
    let verified = verify_bytes(
        &bf16_blob,
        None,
        None,
        &req,
        &MongrelConfig::default(),
        &PageSecurityPolicy::default(),
    )
    .unwrap();
    assert_eq!(verified.pos_offset, 4);
    assert_eq!(verified.captured_origin, 0);

    let rt_ps = LuxRuntime::new(weights.clone(), photon_cfg());
    let rt_rag = LuxRuntime::new(weights.clone(), ragged_cfg(BackingFormat::F32, 32));

    let (gen_ps, rep_ps) = rt_ps
        .generate_greedy_with_prefilled_and_mongrel_kv(&sys, &query, 6, &verified)
        .unwrap();
    let (gen_rag, rep_rag) = rt_rag
        .generate_greedy_with_prefilled_and_mongrel_kv(&sys, &query, 6, &verified)
        .unwrap();
    assert_eq!(rep_ps.pos_offset, 4);
    assert_eq!(rep_rag.pos_offset, 4);
    assert_eq!(rep_ps.skipped_swa_layers.len(), 20);
    assert_eq!(rep_rag.skipped_swa_layers.len(), 20);
    // PhotonSemigroup (post-RoPE direct) and Ragged (inverse-RoPE -> pre-RoPE -> re-RoPE)
    // MUST produce identical logits & greedy tokens after RoPE rebasing!
    assert_eq!(gen_ps.generated_tokens, gen_rag.generated_tokens);

    // Check exact logit agreement at final query position AND untouched SWA layer counts.
    let mut c_ps = rt_ps.new_cache(0, true).unwrap();
    let mut c_rag = rt_rag.new_cache(0, false).unwrap();
    rt_ps.prefill_from_offset(&sys, 0, &mut c_ps).unwrap();
    rt_rag.prefill_from_offset(&sys, 0, &mut c_rag).unwrap();
    let r_ps = hydrate_cache(&weights, &mut c_ps, &verified).unwrap();
    hydrate_cache(&weights, &mut c_rag, &verified).unwrap();
    for &swa_lid in &r_ps.skipped_swa_layers {
        let FullAttnLayerCache::PhotonSemigroup(ps) = &c_ps.full_attn[&swa_lid] else {
            unreachable!();
        };
        assert_eq!(ps.total_tokens(), sys.len());
    }
    let (l_ps, _, _) = rt_ps.prefill_from_offset(&query, 8, &mut c_ps).unwrap();
    let (l_rag, _, _) = rt_rag.prefill_from_offset(&query, 8, &mut c_rag).unwrap();
    let max_diff = l_ps
        .iter()
        .zip(&l_rag)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 2e-3,
        "PhotonSemigroup vs Ragged rebased logit mismatch: {max_diff}"
    );

    // Non-NeoX rope_style fails closed so rebase & Ragged inverse-RoPE pairing cannot mismatch.
    for bad_style in [RopeStyle::Gemma4Proportional, RopeStyle::Norm] {
        let bad_v = verify_bytes(
            &bf16_blob,
            None,
            None,
            &MongrelRequest {
                pos_offset: 4,
                rope_style: Some(bad_style),
                ..MongrelRequest::default()
            },
            &MongrelConfig::default(),
            &PageSecurityPolicy::default(),
        )
        .unwrap();
        assert!(matches!(
            check_page_compatibility(&weights, &bad_v),
            Err(MongrelError::Validation(_))
        ));
    }

    // Wrong prefix_prompt length vs pos_offset fails closed.
    assert!(rt_ps
        .generate_greedy_with_prefilled_and_mongrel_kv(&[5, 6], &query, 2, &verified)
        .is_err());

    // Exceeding SWA sliding_window fails closed.
    let mut small_swa = weights.clone();
    small_swa.profile.sliding_window = 6;
    assert!(matches!(
        check_page_compatibility(&small_swa, &verified),
        Err(MongrelError::Geometry(_))
    ));

    // YaRN-scaled models forbid scalar RoPE rebasing.
    let mut yarn_weights = weights.clone();
    yarn_weights.profile.yarn_factor = Some(4.0);
    assert!(matches!(
        check_page_compatibility(&yarn_weights, &verified),
        Err(MongrelError::Validation(_))
    ));

    // Exact FP64 dot-product invariance across all 3 canonical RopeStyles.
    let (hd, rdim, base) = (64usize, 32usize, 1_000_000.0f64);
    let q0: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.13).sin()).collect();
    let k0: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.29).cos()).collect();
    for style in [
        RopeStyle::Gemma4Proportional,
        RopeStyle::NeoX,
        RopeStyle::Norm,
    ] {
        let mut kd = k0.clone();
        PartialRopeDeltaTable::new_with_options(22, hd, rdim, base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut kd)
            .unwrap();
        let mut kr = k0.clone();
        for d in [5i128, 17] {
            PartialRopeDeltaTable::new_with_options(d, hd, rdim, base, style, 1.0, None)
                .unwrap()
                .apply_in_place(&mut kr)
                .unwrap();
        }
        let mut qs = q0.clone();
        PartialRopeDeltaTable::new_with_options(40, hd, rdim, base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut qs)
            .unwrap();
        let dot_d: f32 = qs.iter().zip(&kd).map(|(a, b)| a * b).sum();
        let dot_r: f32 = qs.iter().zip(&kr).map(|(a, b)| a * b).sum();
        assert!((dot_d - dot_r).abs() < 1e-4, "RoPE style {style:?}");
    }
}

#[test]
fn qwen35_hybrid_mhsp_parity_photon_and_ragged() {
    // head_dim = 32 exercises both MHSP F16 and Q8_0 (which requires head_dim % 32 == 0).
    let weights = TransformerWeights::synthetic_qwen35_hybrid(256, 4, 64, 128, 2, 2, 32, 32, 1337);
    let doc: Vec<u32> = vec![12, 23, 34, 45, 56, 67, 78, 89];
    let query: Vec<u32> = vec![110, 120, 130, 140];
    let mut full = doc.clone();
    full.extend_from_slice(&query);

    let (v1_blob, asym1) =
        capture_mhsp_page(&weights, &doc, false, HybridRecurrentQuant::Fp32, false);
    assert!(
        asym1,
        "captured DeltaNet recurrent state must be asymmetric to validate [NV,DV,DK]->[NV,DK,DV] transpose"
    );
    let (v2_q8_blob, _) = capture_mhsp_page(
        &weights,
        &doc,
        true,
        HybridRecurrentQuant::Int8Group32,
        false,
    );
    let (v2_bf16_rev_blob, _) =
        capture_mhsp_page(&weights, &doc, false, HybridRecurrentQuant::Bf16, true);

    let cfg = MongrelConfig::default();
    let policy = PageSecurityPolicy::default();

    for (cache_label, rt_cfg) in [
        ("photon", photon_cfg()),
        ("ragged_f32", ragged_cfg(BackingFormat::F32, 32)),
    ] {
        let rt = LuxRuntime::new(weights.clone(), rt_cfg);
        let ref_gen = rt.generate_greedy(&full, 6).unwrap();

        // Reference logits at end of full prompt.
        let mut ref_cache = rt.new_cache(0, false).unwrap();
        let (ref_logits, _, _) = rt.prefill(&full, &mut ref_cache).unwrap();

        for (page_label, blob, tol) in [
            ("v1_fp32_f16", &v1_blob, 5e-3f32),
            ("v2_int8_q8", &v2_q8_blob, 2e-2f32),
            ("v2_bf16_f16_reversed_table", &v2_bf16_rev_blob, 2e-2f32),
        ] {
            let verified =
                verify_bytes(blob, None, None, &MongrelRequest::default(), &cfg, &policy).unwrap();
            assert_eq!(verified.format, PageFormat::Mhsp);
            let (hy_gen, rep) = rt
                .generate_greedy_with_mongrel_kv(&query, 6, &verified)
                .unwrap();
            assert_eq!(rep.attn_layers, vec![3], "{cache_label}/{page_label}");
            assert_eq!(
                rep.deltanet_layers,
                vec![0, 1, 2],
                "{cache_label}/{page_label}"
            );
            assert_eq!(
                hy_gen.generated_tokens, ref_gen.generated_tokens,
                "{cache_label}/{page_label} greedy parity mismatch"
            );

            // Verify logit parity directly.
            let mut hy_cache = rt.new_cache(0, false).unwrap();
            hydrate_cache(&weights, &mut hy_cache, &verified).unwrap();
            let (hy_logits, _, _) = rt
                .prefill_from_offset(&query, doc.len() as u64, &mut hy_cache)
                .unwrap();
            let max_diff = ref_logits
                .iter()
                .zip(&hy_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < tol,
                "{cache_label}/{page_label} max_logit_diff={max_diff} >= {tol}"
            );
        }
    }
}

#[test]
fn chsp_cross_family_fail_closed_and_atomic_rollback() {
    let dense = TransformerWeights::synthetic_qwen25_dense(256, 24, 64, 128, 2, 2, 32, 1337);
    let hybrid = TransformerWeights::synthetic_qwen35_hybrid(256, 4, 32, 64, 4, 2, 8, 8, 1337);
    let doc: Vec<u32> = vec![10, 20, 30, 40];
    let cfg = MongrelConfig::default();
    let policy = PageSecurityPolicy::default();

    // 1. Valid CHSP page decodes and verifies cryptographically, then fails closed on Lux!
    let chsp = CascadeStatePage {
        envelope: HybridEnvelope::new(
            HybridFamily::Cascade,
            2,
            128,
            [1; 32],
            [2; 32],
            [3; 32],
            [4; 32],
        ),
        header: CascadeHeader {
            hidden: 32,
            n_mamba: 1,
            n_attn: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            rope_dim: 0,
            ssm_conv_kernel: 4,
            ssm_inner_size: 8,
            ssm_n_groups: 1,
            ssm_state_size: 4,
            ssm_n_heads: 2,
            ssm_head_dim: 4,
            kv_type: CascadeKvType::from_u8(CHSP_KV_TYPE_F16).unwrap(),
            last_hidden_valid: 1,
            position_contract: b"nope".to_vec(),
            layer_pattern: b"M*".to_vec(),
        },
        mamba_layers: vec![CascadeMambaLayer {
            conv_state: vec![0.1f32; 3 * 16],
            ssm_state: vec![0.2f32; 2 * 4 * 4],
        }],
        attn_layers: vec![CascadeAttnLayer {
            k_bytes: quantize_f32_to_f16_bytes(&[0.1f32; 2 * 2 * 8], "k").unwrap(),
            v_bytes: quantize_f32_to_f16_bytes(&[0.2f32; 2 * 2 * 8], "v").unwrap(),
        }],
        last_hidden: vec![0.0f32; 32],
    };
    let chsp_blob = chsp.encode().unwrap();
    let v_chsp = verify_bytes(
        &chsp_blob,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    assert_eq!(v_chsp.format, PageFormat::Chsp);
    assert!(matches!(
        check_page_compatibility(&dense, &v_chsp),
        Err(MongrelError::UnsupportedArchitecture(_))
    ));
    assert!(matches!(
        check_page_compatibility(&hybrid, &v_chsp),
        Err(MongrelError::UnsupportedArchitecture(_))
    ));

    // 2. Cross-family MKKV <-> MHSP and local-SWA (is_global=false) MKKV layers fail closed
    //    at both delta_pos == 0 and delta_pos != 0.
    let sparse_swa = TransformerWeights::synthetic_sparse_global_swa(
        256,
        24,
        64,
        128,
        2,
        2,
        32,
        &[5, 11, 17, 23],
        512,
        1337,
    );
    let mkkv_global_blob = capture_mkkv_page(
        &sparse_swa,
        &doc,
        MongrelKvScope::Fa5To23GlobalOnly,
        KvQuantKind::Bf16,
        false,
    );
    let v_mkkv = verify_bytes(
        &mkkv_global_blob,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    assert!(matches!(
        check_page_compatibility(&hybrid, &v_mkkv),
        Err(MongrelError::UnsupportedArchitecture(_))
    ));
    // Sparse 4-layer MKKV fails closed against 24-layer pure full-attention Qwen25Dense.
    assert!(matches!(
        check_page_compatibility(&dense, &v_mkkv),
        Err(MongrelError::Geometry(_))
    ));

    // Local-SWA-tagged MKKV pages (Full0To23 and FaPlus22):
    // - MUST fail closed on pure-full-attention `dense` (at any pos_offset)
    // - MUST fail closed on `sparse_swa` when delta_pos != 0 (pos_offset > 0)
    // - MUST succeed on `sparse_swa` at delta_pos == 0 (canonical Bolt fa_plus_22 / full_0_23)
    for local_scope in [MongrelKvScope::Full0To23, MongrelKvScope::FaPlus22] {
        let local_blob = capture_mkkv_page(&dense, &doc, local_scope, KvQuantKind::Bf16, false);
        for pos_off in [0u32, 4u32] {
            let v_local = verify_bytes(
                &local_blob,
                None,
                None,
                &MongrelRequest {
                    pos_offset: pos_off,
                    captured_origin: Some(0),
                    ..MongrelRequest::default()
                },
                &cfg,
                &policy,
            )
            .unwrap();
            assert!(matches!(
                check_page_compatibility(&dense, &v_local),
                Err(MongrelError::UnsupportedArchitecture(_))
            ));
            if pos_off == 0 {
                check_page_compatibility(&sparse_swa, &v_local).unwrap();
            } else {
                assert!(matches!(
                    check_page_compatibility(&sparse_swa, &v_local),
                    Err(MongrelError::UnsupportedArchitecture(_))
                ));
            }
        }
    }

    let (mhsp_blob, _) = capture_mhsp_page(&hybrid, &doc, false, HybridRecurrentQuant::Fp32, false);
    let v_mhsp = verify_bytes(
        &mhsp_blob,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    assert!(matches!(
        check_page_compatibility(&dense, &v_mhsp),
        Err(MongrelError::UnsupportedArchitecture(_))
    ));

    // 3. MHSP rejects non-zero pos_offset / captured_origin, has_mtp, ple_conv, indexer, OOB tok.
    assert!(verify_bytes(
        &mhsp_blob,
        None,
        None,
        &MongrelRequest {
            pos_offset: 1,
            ..MongrelRequest::default()
        },
        &cfg,
        &policy
    )
    .is_err());
    assert!(verify_bytes(
        &mhsp_blob,
        None,
        None,
        &MongrelRequest {
            captured_origin: Some(1),
            ..MongrelRequest::default()
        },
        &cfg,
        &policy
    )
    .is_err());

    let mut bad_mhsp = Qwen4StatePage::decode(&mhsp_blob).unwrap();
    bad_mhsp.header.has_mtp = 1;
    let mtp_kv_elems = (bad_mhsp.envelope.n_pos as usize)
        * (bad_mhsp.header.n_kv_heads as usize)
        * (bad_mhsp.header.head_dim as usize);
    bad_mhsp.layers.push(Qwen4LayerState {
        row: Qwen4LayerRow {
            layer_id: bad_mhsp.header.n_layers as u16,
            layer_type: MHSP_LAYER_TYPE_MTP,
            presence: MHSP_PRESENCE_KV,
            pool_stride: 1,
            n_pool: bad_mhsp.envelope.n_pos,
            reserved: 0,
        },
        gdn: None,
        k_bytes: Some(quantize_f32_to_f16_bytes(&vec![0.0f32; mtp_kv_elems], "k").unwrap()),
        v_bytes: Some(quantize_f32_to_f16_bytes(&vec![0.0f32; mtp_kv_elems], "v").unwrap()),
        indexer: None,
    });
    let v_mtp = verify_bytes(
        &bad_mhsp.encode().unwrap(),
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    assert!(matches!(
        check_page_compatibility(&hybrid, &v_mtp),
        Err(MongrelError::UnsupportedArchitecture(_))
    ));

    let mut think_mhsp = Qwen4StatePage::decode(&mhsp_blob).unwrap();
    think_mhsp.header.enable_thinking = 1;
    assert!(think_mhsp.encode().is_err());

    let mut idx_mhsp = Qwen4StatePage::decode(&mhsp_blob).unwrap();
    idx_mhsp.header.idx_hd = 4;
    idx_mhsp.header.idx_kpool = 2;
    for l in &mut idx_mhsp.layers {
        if l.row.layer_type == MHSP_LAYER_TYPE_QSA {
            l.row.presence |= MHSP_PRESENCE_INDEXER;
            l.row.pool_stride = 2;
            l.row.n_pool = 2;
            l.indexer = Some(Qwen4IndexerState {
                ring: vec![0.1f32; 64 * 4],
                pooled_keys: vec![0.1f32; 2 * 4],
            });
        }
    }
    let v_idx = verify_bytes(
        &idx_mhsp.encode().unwrap(),
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    assert!(matches!(
        check_page_compatibility(&hybrid, &v_idx),
        Err(MongrelError::UnsupportedArchitecture(_))
    ));

    // Out-of-range tok_hist fails closed during wire validation, and mismatched vocab fails
    // closed in check_page_compatibility.
    let mut oob_tok = Qwen4StatePage::decode(&mhsp_blob).unwrap();
    oob_tok.tok_hist[0] = 9999;
    let oob_bytes: Vec<u8> = oob_tok
        .tok_hist
        .iter()
        .flat_map(|t| t.to_le_bytes())
        .collect();
    oob_tok.envelope.prefix_token_sha256 = sha256_bytes(&oob_bytes);
    assert!(oob_tok.encode().is_err());
    oob_tok.header.vocab = 10000;
    let v_oob = verify_bytes(
        &oob_tok.encode().unwrap(),
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    assert!(matches!(
        check_page_compatibility(&hybrid, &v_oob),
        Err(MongrelError::Geometry(_))
    ));

    // 4. Unsupported architectures (Qwen38FlashNext, Inkling2LoopMoE, DeepSeekMLA) fail closed.
    for arch in [
        ArchKind::Qwen38FlashNext,
        ArchKind::Inkling2LoopMoE,
        ArchKind::DeepSeekMLA,
    ] {
        let mut fake = dense.clone();
        fake.profile.arch = arch;
        assert!(matches!(
            check_page_compatibility(&fake, &v_mkkv),
            Err(MongrelError::UnsupportedArchitecture(_))
        ));
    }

    // 5. Atomic failure leaves ModelCache bit-for-bit untouched + double-hydration & rollback guard.
    let rt = LuxRuntime::new(hybrid.clone(), photon_cfg());
    let mut cache = rt.new_cache(0, true).unwrap();
    assert!(hydrate_cache(&hybrid, &mut cache, &v_chsp).is_err());
    assert_eq!(cache.seq_len, 0);
    assert!(!cache.is_mongrel_hydrated());
    assert!(cache.deltanet[&0].recurrent_state.iter().all(|&x| x == 0.0));
    assert!(cache.deltanet[&0].conv_state.iter().all(|&x| x == 0.0));

    // Successful hydration sets prefix guard; double hydration & rollback into prefix fail closed.
    hydrate_cache(&hybrid, &mut cache, &v_mhsp).unwrap();
    assert!(cache.is_mongrel_hydrated());
    assert_eq!(cache.mongrel_prefix_len, doc.len());
    assert!(matches!(
        hydrate_cache(&hybrid, &mut cache, &v_mhsp),
        Err(ModelError::MongrelKv(MongrelError::Validation(_)))
    ));
    assert!(matches!(
        cache.rollback_tokens(1, None),
        Err(ModelError::MongrelKv(MongrelError::Validation(_)))
    ));
}

#[test]
fn security_hardening_and_official_conformance_vectors() {
    let dir = ScratchDir::new("sec");
    let elems = usize::from(BOLT_KV_HEADS) * usize::from(BOLT_GLOBAL_HEAD_DIM);
    let (kd, ks) = quantize_mkkv_tensor(&vec![0.25f32; elems], KvQuantKind::Int8Group32).unwrap();
    let (vd, vs) = quantize_mkkv_tensor(&vec![-0.25f32; elems], KvQuantKind::Int8Group32).unwrap();
    let page = MkkvPage {
        scope: MongrelKvScope::Donor23Only,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 1,
        n_kv_heads: BOLT_KV_HEADS,
        is_mixed_v2: false,
        layers: vec![MkkvLayer {
            layer_id: 23,
            head_dim: BOLT_GLOBAL_HEAD_DIM,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: kd,
            v_data: vd,
            k_scales_f16: ks,
            v_scales_f16: vs,
        }],
    };
    let blob = encode_mkkv_v1(&page).unwrap();
    let p_path = dir.path().join("ok.mkkv");
    fs::write(&p_path, &blob).unwrap();

    // 1. Disabled by default fails closed.
    assert!(matches!(
        load_page(
            &MongrelRequest {
                page_path: p_path.clone(),
                ..MongrelRequest::default()
            },
            &MongrelConfig::default()
        ),
        Err(MongrelError::Disabled)
    ));

    let cfg = MongrelConfig {
        allowed_dirs: vec![dir.path().to_path_buf()],
        ..MongrelConfig::default()
    };

    // 2. Traversal, NUL tenant, explicit pins on manifest-less page all fail closed.
    assert!(load_page(
        &MongrelRequest {
            page_path: PathBuf::from("../ok.mkkv"),
            ..MongrelRequest::default()
        },
        &cfg
    )
    .is_err());
    assert!(verify_bytes(
        &blob,
        None,
        None,
        &MongrelRequest {
            tenant_id: Some("bad\0id".into()),
            ..MongrelRequest::default()
        },
        &cfg,
        &PageSecurityPolicy::default()
    )
    .is_err());
    assert!(load_page(
        &MongrelRequest {
            page_path: PathBuf::from("ok.mkkv"),
            base_fingerprint: Some("a".repeat(64)),
            ..MongrelRequest::default()
        },
        &cfg
    )
    .is_err());
    assert!(load_page(
        &MongrelRequest {
            page_path: PathBuf::from("ok.mkkv"),
            system_prompt_sha256: Some(sha256_hex(b"sys")),
            ..MongrelRequest::default()
        },
        &cfg
    )
    .is_err());

    // 3. Normative section-5 isolation salt (including non-zero captured_origin) + standard escape.
    assert_eq!(
        escape_cache_salt("mongrelkv:spoof"),
        "standard:mongrelkv:spoof"
    );
    let orig = verify_bytes(
        &blob,
        None,
        None,
        &MongrelRequest {
            captured_origin: Some(4),
            ..MongrelRequest::default()
        },
        &cfg,
        &PageSecurityPolicy::default(),
    )
    .unwrap();
    let expected_salt =
        try_compute_prefix_cache_isolation_salt("", &[sha256_hex(&blob).as_str()], None, None, 0)
            .unwrap();
    assert_eq!(orig.isolation_salt, expected_salt);

    // 4. POSIX symlink, FIFO, and HMAC key file 0644/0600/symlink enforcement.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let sym_page = dir.path().join("sym.mkkv");
        std::os::unix::fs::symlink(&p_path, &sym_page).unwrap();
        assert!(load_page(
            &MongrelRequest {
                page_path: sym_page,
                ..MongrelRequest::default()
            },
            &cfg
        )
        .is_err());

        let fifo = dir.path().join("trap.mkkv");
        if std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .is_ok_and(|s| s.success())
        {
            assert!(load_page(
                &MongrelRequest {
                    page_path: PathBuf::from("trap.mkkv"),
                    ..MongrelRequest::default()
                },
                &cfg
            )
            .is_err());
        }

        let key_path = dir.path().join("hmac.key");
        fs::write(&key_path, "00112233445566778899aabbccddeeff\n").unwrap();
        fs::set_permissions(&key_path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(read_hmac_key_file(&key_path, "test").is_err());
        fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(read_hmac_key_file(&key_path, "test").unwrap().len(), 16);

        let sym_key = dir.path().join("sym.key");
        std::os::unix::fs::symlink(&key_path, &sym_key).unwrap();
        assert!(read_hmac_key_file(&sym_key, "test").is_err());

        // Symlinked mindfall_base_fingerprint.json fails closed.
        let model_dir = dir.path().join("model_sym");
        fs::create_dir_all(&model_dir).unwrap();
        let real_fp = dir.path().join("real_fp.json");
        fs::write(
            &real_fp,
            serde_json::to_vec(&BaseFingerprint {
                schema: Some(BASE_FINGERPRINT_SCHEMA_V2.into()),
                vo_basis_sha256: Some("b".repeat(64)),
                is_oscar_rv_folded: Some(true),
                ..BaseFingerprint::default()
            })
            .unwrap(),
        )
        .unwrap();
        std::os::unix::fs::symlink(&real_fp, model_dir.join(BASE_FINGERPRINT_FILENAME)).unwrap();
        let mut cfg_fp = cfg.clone();
        assert!(cfg_fp.apply_model_dir_base_fingerprint(&model_dir).is_err());
    }

    // 5. Real mindfall_base_fingerprint.json auto-load & conflict rejection.
    let model_dir = dir.path().join("model_real");
    fs::create_dir_all(&model_dir).unwrap();
    let fp_vo = "c".repeat(64);
    fs::write(
        model_dir.join(BASE_FINGERPRINT_FILENAME),
        serde_json::to_vec(&BaseFingerprint {
            schema: Some(BASE_FINGERPRINT_SCHEMA_V2.into()),
            vo_basis_sha256: Some(fp_vo.clone()),
            is_oscar_rv_folded: Some(true),
            ..BaseFingerprint::default()
        })
        .unwrap(),
    )
    .unwrap();
    let mut cfg_ok = cfg.clone();
    assert!(cfg_ok.apply_model_dir_base_fingerprint(&model_dir).unwrap());
    assert_eq!(
        cfg_ok.policy.expected_base_fingerprint.as_deref(),
        Some(fp_vo.as_str())
    );
    assert_eq!(cfg_ok.policy.expected_is_oscar_rv_folded, Some(true));

    let mut cfg_conflict = cfg.clone();
    cfg_conflict.policy.expected_base_fingerprint = Some("d".repeat(64));
    assert!(cfg_conflict
        .apply_model_dir_base_fingerprint(&model_dir)
        .is_err());

    // 6. Signed manifest + combined .raw checksum + system_prompt binding.
    let hmac_key = b"lux-test-hmac-key-32-bytes-00000".to_vec();
    let raw_bytes = b"document payload for combined checksum";
    let sys_prompt = "You are Lux.";
    let mut man = MemoryPageManifest {
        memory_id: 7,
        content_hash: sha256_hex(raw_bytes),
        checksum: compute_combined_page_checksum(raw_bytes, Some(&blob)),
        system_prompt_sha256: Some(sha256_hex(sys_prompt.as_bytes())),
        base_fingerprint: Some(BaseFingerprint {
            schema: Some(BASE_FINGERPRINT_SCHEMA_V2.into()),
            vo_basis_sha256: Some(fp_vo.clone()),
            is_oscar_rv_folded: Some(true),
            ..BaseFingerprint::default()
        }),
        ..MemoryPageManifest::default()
    };
    man.sign_hmac(&hmac_key).unwrap();
    fs::write(dir.path().join("ok.raw"), raw_bytes).unwrap();
    fs::write(
        dir.path().join("ok.manifest.json"),
        serde_json::to_vec(&man).unwrap(),
    )
    .unwrap();

    cfg_ok.policy.manifest_hmac_key = Some(hmac_key);
    cfg_ok.policy.require_manifest = true;
    cfg_ok.policy.require_checksum = true;
    cfg_ok.policy.require_system_prompt_sha256 = true;
    assert!(load_page(
        &MongrelRequest {
            page_path: PathBuf::from("ok.mkkv"),
            system_prompt: Some(sys_prompt.into()),
            ..MongrelRequest::default()
        },
        &cfg_ok
    )
    .is_ok());
    assert!(load_page(
        &MongrelRequest {
            page_path: PathBuf::from("ok.mkkv"),
            system_prompt: Some("wrong system prompt".into()),
            ..MongrelRequest::default()
        },
        &cfg_ok
    )
    .is_err());

    // System-prompt-bound manifest MUST fail closed when caller omits system_prompt &
    // system_prompt_sha256, EVEN when policy.require_system_prompt_sha256 == false!
    let mut cfg_relaxed = cfg.clone();
    cfg_relaxed.policy.require_system_prompt_sha256 = false;
    cfg_relaxed.policy.expected_system_prompt_sha256 = None;
    assert!(matches!(
        load_page(
            &MongrelRequest {
                page_path: PathBuf::from("ok.mkkv"),
                ..MongrelRequest::default()
            },
            &cfg_relaxed
        ),
        Err(MongrelError::Security(_))
    ));
    assert!(matches!(
        verify_bytes(
            &blob,
            Some(man.clone()),
            Some(raw_bytes),
            &MongrelRequest::default(),
            &cfg_relaxed,
            &PageSecurityPolicy::default()
        ),
        Err(MongrelError::Security(_))
    ));

    // 7. Dynamic official MongrelKV conformance/vectors.json (MONGRELKV_CONFORMANCE_DIR or sibling).
    let conf_dir = std::env::var_os("MONGRELKV_CONFORMANCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../mongrelkv/conformance")
        });
    if !conf_dir.join("vectors.json").is_file() {
        if std::env::var_os("MONGRELKV_CONFORMANCE_DIR").is_some()
            || std::env::var("MONGRELKV_REQUIRE_CONFORMANCE").as_deref() == Ok("1")
        {
            panic!(
                "required MongrelKV conformance fixtures missing at {}",
                conf_dir.display()
            );
        }
        return;
    }
    let root: serde_json::Value =
        serde_json::from_slice(&fs::read(conf_dir.join("vectors.json")).unwrap()).unwrap();

    let f32_slices_sha256 = |slices: &[&[f32]]| -> String {
        let mut raw = Vec::new();
        for sl in slices {
            for &x in *sl {
                raw.extend_from_slice(&x.to_le_bytes());
            }
        }
        sha256_hex(&raw)
    };

    let pos = root["positive"].as_array().unwrap();
    assert_eq!(pos.len(), 15, "expected 15 v1.2.0 positive vectors");
    for v in pos {
        let id = v["id"].as_str().unwrap();
        let bytes = fs::read(conf_dir.join(v["path"].as_str().unwrap())).unwrap();
        assert_eq!(sha256_hex(&bytes), v["sha256"].as_str().unwrap(), "{id}");
        assert_eq!(
            crc32_ieee(&bytes),
            v["crc32"].as_u64().unwrap() as u32,
            "{id}"
        );
        match v["format"].as_str().unwrap() {
            "MKKV" => {
                let strict_bolt = v
                    .get("strict_bolt_geometry")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(true);
                let p = decode_mkkv_with_options(&bytes, strict_bolt)
                    .unwrap_or_else(|e| panic!("decode {id}: {e}"));
                assert_eq!(p.n_tokens, v["n_tokens"].as_u64().unwrap() as u32, "{id}");
                assert_eq!(p.scope.as_str(), v["scope"].as_str().unwrap(), "{id}");
                let mut f32_le = Vec::new();
                for (li, l) in p.layers.iter().enumerate() {
                    let (k, val) = dequantize_mkkv_layer_with_scope_to_f32(
                        l,
                        p.scope,
                        p.quant,
                        p.n_tokens,
                        p.n_kv_heads,
                    )
                    .unwrap_or_else(|e| panic!("dequant {id} layer {}: {e}", l.layer_id));
                    assert!(k.iter().chain(&val).all(|x| x.is_finite()), "{id}");
                    if li == 0 {
                        let exp_first8: Vec<f32> = v["dequant_f32_first8"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_f64().unwrap() as f32)
                            .collect();
                        assert_eq!(&k[..8], exp_first8.as_slice(), "{id} first8 mismatch");
                    }
                    for &x in &k {
                        f32_le.extend_from_slice(&x.to_le_bytes());
                    }
                    if p.scope.is_k_only_mla() {
                        assert!(val.is_empty(), "{id} MLA layer must return empty V");
                    } else {
                        for &x in &val {
                            f32_le.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                }
                assert_eq!(
                    sha256_hex(&f32_le),
                    v["dequant_f32_le_sha256"].as_str().unwrap(),
                    "{id} dequant_f32_le_sha256 mismatch"
                );
            }
            "MHSP" => {
                let p = Qwen4StatePage::decode(&bytes).unwrap();
                assert_eq!(
                    p.envelope.n_pos,
                    v["n_pos"].as_u64().unwrap() as u32,
                    "{id}"
                );
                let gdn_states: Vec<&[f32]> = p
                    .layers
                    .iter()
                    .filter_map(|l| l.gdn.as_ref().and_then(|g| g.state.as_deref()))
                    .collect();
                assert_eq!(
                    f32_slices_sha256(&gdn_states),
                    v["decoded_state_f32_le_sha256"].as_str().unwrap(),
                    "{id} gdn state digest"
                );
                let mut kv_vecs = Vec::new();
                for l in &p.layers {
                    if let (Some(k), Some(val)) = (&l.k_bytes, &l.v_bytes) {
                        kv_vecs.push(
                            dequantize_hybrid_kv_to_f32(
                                k,
                                p.header.kv_type.is_q8_0(),
                                p.envelope.n_pos,
                                p.header.n_kv_heads,
                                p.header.head_dim,
                                "k",
                            )
                            .unwrap(),
                        );
                        kv_vecs.push(
                            dequantize_hybrid_kv_to_f32(
                                val,
                                p.header.kv_type.is_q8_0(),
                                p.envelope.n_pos,
                                p.header.n_kv_heads,
                                p.header.head_dim,
                                "v",
                            )
                            .unwrap(),
                        );
                    }
                }
                let kv_refs: Vec<&[f32]> = kv_vecs.iter().map(Vec::as_slice).collect();
                assert_eq!(
                    f32_slices_sha256(&kv_refs),
                    v["decoded_kv_f32_le_sha256"].as_str().unwrap(),
                    "{id} kv digest"
                );
                assert_eq!(
                    f32_slices_sha256(&[p.ple_conv.as_slice()]),
                    v["ple_conv_f32_le_sha256"].as_str().unwrap(),
                    "{id} ple_conv digest"
                );
            }
            "CHSP" => {
                let p = CascadeStatePage::decode(&bytes).unwrap();
                assert_eq!(
                    p.envelope.n_pos,
                    v["n_pos"].as_u64().unwrap() as u32,
                    "{id}"
                );
                let ssm_slices: Vec<&[f32]> = p
                    .mamba_layers
                    .iter()
                    .map(|l| l.ssm_state.as_slice())
                    .collect();
                assert_eq!(
                    f32_slices_sha256(&ssm_slices),
                    v["decoded_ssm_f32_le_sha256"].as_str().unwrap(),
                    "{id} ssm digest"
                );
                let mut kv_vecs = Vec::new();
                for l in &p.attn_layers {
                    kv_vecs.push(
                        dequantize_hybrid_kv_to_f32(
                            &l.k_bytes,
                            p.header.kv_type.is_q8_0(),
                            p.envelope.n_pos,
                            p.header.n_kv_heads,
                            p.header.head_dim,
                            "k",
                        )
                        .unwrap(),
                    );
                    kv_vecs.push(
                        dequantize_hybrid_kv_to_f32(
                            &l.v_bytes,
                            p.header.kv_type.is_q8_0(),
                            p.envelope.n_pos,
                            p.header.n_kv_heads,
                            p.header.head_dim,
                            "v",
                        )
                        .unwrap(),
                    );
                }
                let kv_refs: Vec<&[f32]> = kv_vecs.iter().map(Vec::as_slice).collect();
                assert_eq!(
                    f32_slices_sha256(&kv_refs),
                    v["decoded_kv_f32_le_sha256"].as_str().unwrap(),
                    "{id} kv digest"
                );
                assert_eq!(
                    f32_slices_sha256(&[p.last_hidden.as_slice()]),
                    v["last_hidden_f32_le_sha256"].as_str().unwrap(),
                    "{id} last_hidden digest"
                );
            }
            other => panic!("unexpected conformance format {other}"),
        }
    }

    let neg = root["negative"].as_array().unwrap();
    assert_eq!(neg.len(), 38, "expected 38 v1.2.0 negative vectors");
    for v in neg {
        let id = v["id"].as_str().unwrap();
        let exp_err = v["expected_error"].as_str().unwrap();
        let bytes = fs::read(conf_dir.join(v["path"].as_str().unwrap())).unwrap();
        let strict_bolt = v
            .get("strict_bolt_geometry")
            .and_then(|b| b.as_bool())
            .unwrap_or(true);
        let err_msg = match PageFormat::detect(&bytes) {
            Ok(PageFormat::Mkkv) => decode_mkkv_with_options(&bytes, strict_bolt)
                .expect_err(&format!("negative MKKV fixture must fail: {id}"))
                .to_string(),
            Ok(PageFormat::Mhsp) => Qwen4StatePage::decode(&bytes)
                .expect_err(&format!("negative MHSP fixture must fail: {id}"))
                .to_string(),
            Ok(PageFormat::Chsp) => CascadeStatePage::decode(&bytes)
                .expect_err(&format!("negative CHSP fixture must fail: {id}"))
                .to_string(),
            Err(e) => e.to_string(),
        };
        assert_matches_expected_error(id, exp_err, &err_msg);
    }

    // Numeric parity vector (68th vector in v1.2.0 suite: direct FP32 division boundary).
    let q8_par = &root["numeric_parity"]["q8_0_direct_division_boundary"];
    let q8_inp: Vec<f32> = q8_par["input_f32_32"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    let q8_got = quantize_f32_to_q8_0_bytes(&q8_inp, "q8_0_parity").unwrap();
    let q8_hex: String = q8_got.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        q8_hex,
        q8_par["expected_q8_0_hex"].as_str().unwrap(),
        "q8_0_direct_division_boundary mismatch"
    );

    let rope_vecs = root["rope"].as_array().unwrap();
    assert_eq!(rope_vecs.len(), 3);
    for v in rope_vecs {
        let style = match v["style"].as_str().unwrap() {
            "gemma4_proportional" => RopeStyle::Gemma4Proportional,
            "neox" => RopeStyle::NeoX,
            "norm" => RopeStyle::Norm,
            other => panic!("unknown style {other}"),
        };
        let mut inp = read_f32_le_file(&conf_dir.join(v["input_f32_path"].as_str().unwrap()));
        let exp = read_f32_le_file(&conf_dir.join(v["expected_f32_path"].as_str().unwrap()));
        let head_dim = v["head_dim"].as_u64().unwrap() as usize;
        let tol = v["max_abs_tol"].as_f64().unwrap() as f32;
        let tbl = PartialRopeDeltaTable::new_with_options(
            v["delta_pos"].as_i64().unwrap() as i128,
            head_dim,
            v["rope_dim"].as_u64().unwrap() as usize,
            v["rope_base"].as_f64().unwrap(),
            style,
            v["freq_scale"].as_f64().unwrap(),
            None,
        )
        .unwrap();
        for head in inp.chunks_exact_mut(head_dim) {
            tbl.apply_in_place(head).unwrap();
        }
        for (a, b) in inp.iter().zip(&exp) {
            assert!((a - b).abs() <= tol, "rope vector {} diff > {tol}", v["id"]);
        }
    }

    let sec = &root["security"];
    let bb = &sec["bound_bundle"];
    let bb_page = fs::read(conf_dir.join(bb["page_path"].as_str().unwrap())).unwrap();
    let bb_raw = fs::read(conf_dir.join(bb["raw_path"].as_str().unwrap())).unwrap();
    let bb_man = parse_manifest_json(
        &fs::read(conf_dir.join(bb["manifest_path"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    let bb_dec = decode_mkkv(&bb_page).unwrap();
    let bb_pol = PageSecurityPolicy {
        expected_crc32: Some(bb["expected_crc32"].as_u64().unwrap() as u32),
        expected_sha256: Some(bb["expected_page_sha256"].as_str().unwrap().into()),
        expected_system_prompt_sha256: Some(
            bb["expected_system_prompt_sha256"].as_str().unwrap().into(),
        ),
        expected_base_fingerprint: Some(bb["expected_vo_basis_sha256"].as_str().unwrap().into()),
        expected_is_oscar_rv_folded: bb["expected_is_oscar_rv_folded"].as_bool(),
        manifest_hmac_key: Some(bb["hmac_key_utf8"].as_str().unwrap().as_bytes().to_vec()),
        require_manifest: true,
        require_checksum: true,
        require_system_prompt_sha256: true,
        require_base_fingerprint: true,
        ..PageSecurityPolicy::default()
    };
    verify_page_security(
        &bb_page,
        &bb_pol,
        Some(&bb_man),
        Some(&bb_raw),
        Some(&bb_dec),
        None,
        Some(bb["expected_system_prompt_sha256"].as_str().unwrap()),
        Some(bb["expected_vo_basis_sha256"].as_str().unwrap()),
    )
    .unwrap();

    let salt_g = &sec["cache_salt_golden"];
    let refs: Vec<&str> = salt_g["page_sha256s"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    let got_salt = try_compute_prefix_cache_isolation_salt(
        salt_g["tenant_id"].as_str().unwrap(),
        &refs,
        salt_g["system_prompt_sha256"].as_str(),
        salt_g["base_fingerprint"].as_str(),
        salt_g["pos_offset"].as_u64().unwrap() as u32,
    )
    .unwrap();
    assert_eq!(got_salt, salt_g["expected_salt"].as_str().unwrap());
    assert_eq!(
        escape_standard_cache_salt("mongrelkv:spoof"),
        "standard:mongrelkv:spoof"
    );

    let hmac_g = &sec["hmac_golden"];
    let hkey = hmac_g["hmac_key_utf8"].as_str().unwrap().as_bytes();
    for mf_key in ["manifest_path", "pretty_manifest_path"] {
        let mbytes = fs::read(conf_dir.join(hmac_g[mf_key].as_str().unwrap())).unwrap();
        let man = parse_manifest_json(&mbytes).unwrap();
        assert_eq!(
            man.manifest_hmac_hex.as_deref(),
            hmac_g["expected_hmac_hex"].as_str()
        );
        man.verify_hmac(hkey).unwrap();
    }

    let neg_sec = root["negative_security"].as_array().unwrap();
    assert_eq!(neg_sec.len(), 8);
    for entry in neg_sec {
        let id = entry["id"].as_str().unwrap();
        match id {
            "corrupt_crc32" => {
                let bytes = fs::read(conf_dir.join(entry["page_path"].as_str().unwrap())).unwrap();
                let pol = PageSecurityPolicy {
                    expected_crc32: Some(entry["expected_crc32"].as_u64().unwrap() as u32),
                    ..PageSecurityPolicy::default()
                };
                assert!(
                    verify_page_security(&bytes, &pol, None, None, None, None, None, None).is_err()
                );
            }
            "wrong_hmac_key" => {
                let mbytes =
                    fs::read(conf_dir.join(entry["manifest_path"].as_str().unwrap())).unwrap();
                let man = parse_manifest_json(&mbytes).unwrap();
                let wk = entry["wrong_hmac_key_utf8"].as_str().unwrap().as_bytes();
                assert!(man.verify_hmac(wk).is_err());
            }
            "system_prompt_sha256_mismatch" => {
                let pb = fs::read(conf_dir.join(entry["page_path"].as_str().unwrap())).unwrap();
                let rb = fs::read(conf_dir.join(entry["raw_path"].as_str().unwrap())).unwrap();
                let man = parse_manifest_json(
                    &fs::read(conf_dir.join(entry["manifest_path"].as_str().unwrap())).unwrap(),
                )
                .unwrap();
                let dec = decode_mkkv(&pb).unwrap();
                assert!(verify_page_security(
                    &pb,
                    &PageSecurityPolicy::default(),
                    Some(&man),
                    Some(&rb),
                    Some(&dec),
                    None,
                    entry["wrong_system_prompt_sha256"].as_str(),
                    None
                )
                .is_err());
            }
            "base_fingerprint_mismatch" => {
                let pb = fs::read(conf_dir.join(entry["page_path"].as_str().unwrap())).unwrap();
                let rb = fs::read(conf_dir.join(entry["raw_path"].as_str().unwrap())).unwrap();
                let man = parse_manifest_json(
                    &fs::read(conf_dir.join(entry["manifest_path"].as_str().unwrap())).unwrap(),
                )
                .unwrap();
                let dec = decode_mkkv(&pb).unwrap();
                assert!(verify_page_security(
                    &pb,
                    &PageSecurityPolicy::default(),
                    Some(&man),
                    Some(&rb),
                    Some(&dec),
                    None,
                    None,
                    entry["wrong_vo_basis_sha256"].as_str()
                )
                .is_err());
            }
            "manifest_less_provenance_bypass" => {
                let pb = fs::read(conf_dir.join(entry["page_path"].as_str().unwrap())).unwrap();
                let dec = decode_mkkv(&pb).unwrap();
                let pol = PageSecurityPolicy {
                    expected_system_prompt_sha256: entry["expected_system_prompt_sha256"]
                        .as_str()
                        .map(str::to_string),
                    expected_base_fingerprint: entry["expected_vo_basis_sha256"]
                        .as_str()
                        .map(str::to_string),
                    ..PageSecurityPolicy::default()
                };
                assert!(
                    verify_page_security(&pb, &pol, None, None, Some(&dec), None, None, None)
                        .is_err()
                );
            }
            "unbound_hmac_manifest" => {
                let pb = fs::read(conf_dir.join(entry["page_path"].as_str().unwrap())).unwrap();
                let rb = fs::read(conf_dir.join(entry["raw_path"].as_str().unwrap())).unwrap();
                let man = parse_manifest_json(
                    &fs::read(conf_dir.join(entry["manifest_path"].as_str().unwrap())).unwrap(),
                )
                .unwrap();
                let dec = decode_mkkv(&pb).unwrap();
                let pol = PageSecurityPolicy {
                    manifest_hmac_key: Some(
                        entry["hmac_key_utf8"].as_str().unwrap().as_bytes().to_vec(),
                    ),
                    ..PageSecurityPolicy::default()
                };
                assert!(verify_page_security(
                    &pb,
                    &pol,
                    Some(&man),
                    Some(&rb),
                    Some(&dec),
                    None,
                    None,
                    None
                )
                .is_err());
            }
            "unknown_field_manifest" | "duplicate_key_manifest" => {
                let mbytes =
                    fs::read(conf_dir.join(entry["manifest_path"].as_str().unwrap())).unwrap();
                assert!(parse_manifest_json(&mbytes).is_err(), "{id} must reject");
            }
            other => panic!("unhandled negative_security vector {other}"),
        }
    }
}

fn assert_matches_expected_error(id: &str, exp_err: &str, msg: &str) {
    let lower = msg.to_ascii_lowercase();
    let ok = match exp_err {
        "bad_magic" => lower.contains("magic"),
        "bad_version" => lower.contains("version"),
        "truncated" => {
            lower.contains("truncat") || lower.contains("too short") || lower.contains("size")
        }
        "trailing_bytes" => lower.contains("trailing"),
        "nonzero_flags" => lower.contains("flag"),
        "enable_thinking_forbidden" => lower.contains("enable_thinking") || lower.contains("flag"),
        "invalid_quant_id" => {
            lower.contains("quant") || lower.contains("restricted") || lower.contains("forbidden")
        }
        "unsupported_kv_type" => lower.contains("kv_type") || lower.contains("f32"),
        "non_canonical_int8" => lower.contains("-128") || lower.contains("non-canonical"),
        "negative_scale" => lower.contains("negative"),
        "non_canonical_zero_scale" => lower.contains("zero scale"),
        "non_finite" => lower.contains("non-finite") || lower.contains("finite"),
        "prefix_sha_mismatch" => {
            lower.contains("prefix_token_sha256") || lower.contains("mismatch")
        }
        "invalid_layer_id" => lower.contains("layer") || lower.contains("is_global"),
        "n_pos_exceeds_tmax" => lower.contains("n_pos") || lower.contains("tmax"),
        "invalid_header" => {
            lower.contains("head_dim")
                || lower.contains("header")
                || lower.contains("ssm_inner")
                || lower.contains("layer_pattern")
                || lower.contains("position_contract")
                || lower.contains("printable")
                || lower.contains("power of 2")
        }
        other => panic!("unmapped expected_error {other:?} for fixture {id}"),
    };
    assert!(
        ok,
        "fixture {id}: expected error category {exp_err:?}, got unrelated error: {msg}"
    );
}

fn read_f32_le_file(path: &Path) -> Vec<f32> {
    let raw = fs::read(path).unwrap();
    assert_eq!(raw.len() % 4, 0);
    let mut out = Vec::with_capacity(raw.len() / 4);
    let mut i = 0;
    while i < raw.len() {
        out.push(f32::from_le_bytes([
            raw[i],
            raw[i + 1],
            raw[i + 2],
            raw[i + 3],
        ]));
        i += 4;
    }
    out
}

#[test]
fn extract_and_rehydrate_roundtrip_mkkv_fa_plus_22_and_mhsp_v2() {
    use lux_model::mongrelkv::{extract_mhsp_page, extract_mkkv_page};

    let cfg = MongrelConfig::default();
    let policy = PageSecurityPolicy::default();

    // 1. MKKV extract -> hydrate round-trip for BOTH fa_5_11_17_23 (mixed v2) and fa_plus_22!
    let globals = [5usize, 11, 17, 23];
    let sparse_w = TransformerWeights::synthetic_sparse_global_swa(
        256, 24, 64, 128, 2, 2, 32, &globals, 512, 4242,
    );
    let doc: Vec<u32> = vec![10, 20, 30, 40];
    let query: Vec<u32> = vec![70, 71, 72];
    let rt = LuxRuntime::new(sparse_w.clone(), photon_cfg());
    let mut live_cache = rt.new_cache(0, true).unwrap();
    rt.prefill_from_offset(&doc, 0, &mut live_cache).unwrap();

    // Extract mixed v2 fa_5_11_17_23 (l23=int8_g32, rest=int4_g32) and re-hydrate.
    let v2_blob = extract_mkkv_page(
        &sparse_w,
        &live_cache,
        MongrelKvScope::Fa5To23GlobalOnly,
        KvQuantKind::Int4Group32,
        true,
    )
    .unwrap();
    let v2_verified = verify_bytes(
        &v2_blob,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    let (out_v2, rep_v2) = rt
        .generate_greedy_with_mongrel_kv(&query, 4, &v2_verified)
        .unwrap();
    assert_eq!(rep_v2.attn_layers, vec![5, 11, 17, 23]);
    assert_eq!(rep_v2.skipped_swa_layers.len(), 20);
    assert_eq!(out_v2.generated_tokens.len(), 4);

    // Extract fa_plus_22 (global + layer 22) and re-hydrate at pos_offset=0.
    let p22_blob = extract_mkkv_page(
        &sparse_w,
        &live_cache,
        MongrelKvScope::FaPlus22,
        KvQuantKind::Int8Group32,
        false,
    )
    .unwrap();
    let p22_verified = verify_bytes(
        &p22_blob,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    let (out_p22, rep_p22) = rt
        .generate_greedy_with_mongrel_kv(&query, 4, &p22_verified)
        .unwrap();
    assert_eq!(rep_p22.attn_layers, vec![5, 11, 17, 22, 23]);
    assert_eq!(rep_p22.skipped_swa_layers.len(), 19);
    assert!(!rep_p22.skipped_swa_layers.contains(&22));
    assert_eq!(out_p22.generated_tokens.len(), 4);

    // 2. MHSP v2 extract -> hydrate bit-exact / greedy parity round-trip on Qwen35Hybrid!
    let hybrid_w = TransformerWeights::synthetic_qwen35_hybrid(256, 4, 64, 128, 2, 2, 32, 32, 777);
    let rt_h = LuxRuntime::new(hybrid_w.clone(), photon_cfg());
    let mut full_prompt = doc.clone();
    full_prompt.extend_from_slice(&query);
    let ref_gen = rt_h.generate_greedy(&full_prompt, 5).unwrap();

    let mut h_cache = rt_h.new_cache(0, true).unwrap();
    rt_h.prefill_from_offset(&doc, 0, &mut h_cache).unwrap();
    let mhsp_v1 =
        extract_mhsp_page(&hybrid_w, &h_cache, &doc, false, HybridRecurrentQuant::Fp32).unwrap();
    let v_mhsp_v1 = verify_bytes(
        &mhsp_v1,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    let (gen_v1, rep_v1) = rt_h
        .generate_greedy_with_mongrel_kv(&query, 5, &v_mhsp_v1)
        .unwrap();
    assert_eq!(rep_v1.n_tokens, doc.len() as u32);
    assert_eq!(gen_v1.generated_tokens, ref_gen.generated_tokens);

    let mhsp_v2 = extract_mhsp_page(
        &hybrid_w,
        &h_cache,
        &doc,
        true,
        HybridRecurrentQuant::Int8Group32,
    )
    .unwrap();
    let v_mhsp_v2 = verify_bytes(
        &mhsp_v2,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    let (gen_v2, rep_v2_h) = rt_h
        .generate_greedy_with_mongrel_kv(&query, 5, &v_mhsp_v2)
        .unwrap();
    assert_eq!(rep_v2_h.n_tokens, doc.len() as u32);
    assert_eq!(gen_v2.generated_tokens.len(), 5);

    // Out-of-vocab prefix token must be rejected during MHSP extraction (matching check_mhsp_compat).
    let mut bad_doc = doc.clone();
    bad_doc[0] = hybrid_w.profile.vocab_size as u32;
    let err = extract_mhsp_page(
        &hybrid_w,
        &h_cache,
        &bad_doc,
        false,
        HybridRecurrentQuant::Fp32,
    )
    .expect_err("out-of-vocab prefix token must fail MHSP extraction");
    assert!(err.to_string().contains("vocab"), "unexpected error: {err}");

    // 3. Full0To23 extract -> hydrate round-trip on Bolt sparse+SWA, and fail-closed on mismatched dense layer_types.
    let full_blob = extract_mkkv_page(
        &sparse_w,
        &live_cache,
        MongrelKvScope::Full0To23,
        KvQuantKind::Int8Group32,
        false,
    )
    .unwrap();
    let full_verified = verify_bytes(
        &full_blob,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    let (full_out, full_rep) = rt
        .generate_greedy_with_mongrel_kv(&query, 3, &full_verified)
        .unwrap();
    assert_eq!(full_rep.attn_layers.len(), 24);
    assert!(full_rep.skipped_swa_layers.is_empty());
    assert_eq!(full_out.generated_tokens.len(), 3);

    let dense_w = TransformerWeights::synthetic_qwen25_dense(256, 24, 64, 128, 2, 2, 32, 9191);
    let rt_d = LuxRuntime::new(dense_w.clone(), photon_cfg());
    let mut d_cache = rt_d.new_cache(0, true).unwrap();
    rt_d.prefill_from_offset(&doc, 0, &mut d_cache).unwrap();
    let dense_err = extract_mkkv_page(
        &dense_w,
        &d_cache,
        MongrelKvScope::Full0To23,
        KvQuantKind::Int8Group32,
        false,
    )
    .expect_err(
        "extract_mkkv_page must fail closed when model layer_types disagree with MKKV is_global",
    );
    assert!(
        matches!(dense_err, MongrelError::Geometry(_)),
        "unexpected err: {dense_err}"
    );

    // 4. Manifest valid_from_ts / valid_to_ts window is enforced by default whenever a manifest is present.
    let expired = MemoryPageManifest {
        valid_from_ts: 1,
        valid_to_ts: 2,
        ..MemoryPageManifest::default()
    };
    let err_exp = verify_bytes(
        &v2_blob,
        Some(expired),
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .expect_err("expired manifest must fail closed by default");
    assert!(
        matches!(err_exp, MongrelError::Security(_)),
        "unexpected err: {err_exp}"
    );

    let future = MemoryPageManifest {
        valid_from_ts: i64::MAX - 10,
        valid_to_ts: 0,
        ..MemoryPageManifest::default()
    };
    let err_fut = verify_bytes(
        &v2_blob,
        Some(future),
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .expect_err("not-yet-valid manifest must fail closed by default");
    assert!(
        matches!(err_fut, MongrelError::Security(_)),
        "unexpected err: {err_fut}"
    );

    let unbounded = MemoryPageManifest {
        valid_from_ts: 1,
        valid_to_ts: 0,
        ..MemoryPageManifest::default()
    };
    verify_bytes(
        &v2_blob,
        Some(unbounded),
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .expect("valid_to_ts == 0 remains unbounded");
}

#[test]
fn gemma4_30l_60l_e2b_scope8_generic_global_and_fail_closed() {
    fn build_scope8_bf16(
        ver: u16,
        nkv: u16,
        ntok: u32,
        lids: &[u16],
        hd: u16,
        v1_is_glob: u8,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"MKKV");
        out.extend_from_slice(&ver.to_le_bytes());
        out.push(8u8);
        out.push(if ver == 1 { 0u8 } else { 0xFFu8 });
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&nkv.to_le_bytes());
        out.extend_from_slice(&ntok.to_le_bytes());
        out.extend_from_slice(&(lids.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let dlen = ntok * u32::from(nkv) * u32::from(hd) * 2;
        for &lid in lids {
            out.extend_from_slice(&lid.to_le_bytes());
            out.extend_from_slice(&hd.to_le_bytes());
            if ver == 1 {
                out.push(v1_is_glob);
                out.push(0u8);
            } else {
                out.push(1u8);
                out.push(0u8);
                out.push(0u8);
                out.push(0u8);
            }
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for _ in 0..dlen {
                out.extend_from_slice(&0x3F80u16.to_le_bytes());
            }
        }
        out
    }

    let cfg = MongrelConfig::default();
    let policy = PageSecurityPolicy::default();

    for (ver, nkv, lids) in [
        (2u16, 2u16, vec![5u16, 11, 17, 23, 29]),
        (1u16, 4u16, vec![5u16, 11, 17, 23, 29, 35, 41, 47, 53, 59]),
        (2u16, 1u16, vec![4u16, 9, 14]),
    ] {
        let wire = build_scope8_bf16(ver, nkv, 4, &lids, 64, 1);
        let verified = verify_bytes(
            &wire,
            None,
            None,
            &MongrelRequest {
                pos_offset: 8,
                ..MongrelRequest::default()
            },
            &cfg,
            &policy,
        )
        .expect("scope_id=8 generic_global must verify");
        assert_eq!(verified.n_tokens, 4);
        let lux_model::mongrelkv::MongrelPayload::Mkkv(mkkv) = &verified.payload else {
            panic!("expected MKKV");
        };
        assert_eq!(mkkv.scope, MongrelKvScope::GenericGlobal);
        let got_lids: Vec<u16> = mkkv.layers.iter().map(|l| l.layer_id).collect();
        assert_eq!(got_lids, lids);
        assert!(mkkv.layers.iter().all(|l| l.is_global));

        // Manifest layer_set mismatch must fail closed
        let bad_man = MemoryPageManifest {
            layer_set: vec![5, 11],
            ..MemoryPageManifest::default()
        };
        assert!(
            verify_bytes(
                &wire,
                Some(bad_man),
                None,
                &MongrelRequest::default(),
                &cfg,
                &policy,
            )
            .is_err(),
            "manifest layer_set mismatch must fail closed on scope_id=8"
        );
    }

    // Negative scope_id=8 cases
    for bad in [
        build_scope8_bf16(2, 2, 1, &[11, 5], 64, 1),
        build_scope8_bf16(2, 2, 1, &[5, 5], 64, 1),
        build_scope8_bf16(1, 2, 1, &[5, 11], 64, 0),
        build_scope8_bf16(2, 2, 1, &[], 64, 1),
        build_scope8_bf16(2, 1, 1, &(0u16..65).collect::<Vec<_>>(), 32, 1),
    ] {
        assert!(
            verify_bytes(&bad, None, None, &MongrelRequest::default(), &cfg, &policy,).is_err(),
            "malformed scope_id=8 must fail closed"
        );
    }
}

#[test]
fn mkkv_v120_fwht_hydration_and_generic_mla_fail_closed() {
    use lux_model::mongrelkv::extract_mkkv_page;

    let globals = [5usize, 11, 17, 23];
    let sparse_w = TransformerWeights::synthetic_sparse_global_swa(
        256, 24, 64, 128, 2, 2, 32, &globals, 512, 4242,
    );
    let sys: Vec<u32> = vec![5, 6, 7, 8];
    let doc: Vec<u32> = vec![10, 20, 30, 40];
    let query: Vec<u32> = vec![70, 71, 72];
    let cfg = MongrelConfig::default();
    let policy = PageSecurityPolicy::default();

    let rt = LuxRuntime::new(sparse_w.clone(), photon_cfg());
    let mut live_cache = rt.new_cache(0, true).unwrap();
    rt.prefill_from_offset(&doc, 0, &mut live_cache).unwrap();

    // Reference BF16 baseline at pos_offset=0 and pos_offset=4 for numerical parity checks.
    let bf16_ref_blob = extract_mkkv_page(
        &sparse_w,
        &live_cache,
        MongrelKvScope::Fa5To23GlobalOnly,
        KvQuantKind::Bf16,
        false,
    )
    .unwrap();
    let bf16_v0 = verify_bytes(
        &bf16_ref_blob,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    let mut ref_c0 = rt.new_cache(0, false).unwrap();
    hydrate_cache(&sparse_w, &mut ref_c0, &bf16_v0).unwrap();
    let (ref_logits_0, _, _) = rt
        .prefill_from_offset(&query, doc.len() as u64, &mut ref_c0)
        .unwrap();

    let bf16_v4 = verify_bytes(
        &bf16_ref_blob,
        None,
        None,
        &MongrelRequest {
            pos_offset: sys.len() as u32,
            captured_origin: Some(0),
            ..MongrelRequest::default()
        },
        &cfg,
        &policy,
    )
    .unwrap();
    let mut ref_c4 = rt.new_cache(0, false).unwrap();
    rt.prefill_from_offset(&sys, 0, &mut ref_c4).unwrap();
    hydrate_cache(&sparse_w, &mut ref_c4, &bf16_v4).unwrap();
    let (ref_logits_4, _, _) = rt
        .prefill_from_offset(&query, (sys.len() + doc.len()) as u64, &mut ref_c4)
        .unwrap();

    // 1. layer_quant_id 4 (k_int8_v_int4_g32_fwht) & 5 (k_int4_v_int4_g32_fwht):
    //    extract -> verify -> hydrate at BOTH pos_offset=0 and RoPE-rebased pos_offset=4
    //    across Fa5To23GlobalOnly and GenericGlobal, checking finite bounded logit parity.
    for scope in [
        MongrelKvScope::Fa5To23GlobalOnly,
        MongrelKvScope::GenericGlobal,
    ] {
        for quant in [
            KvQuantKind::KInt8VInt4Group32Fwht,
            KvQuantKind::KInt4VInt4Group32Fwht,
        ] {
            let blob = extract_mkkv_page(&sparse_w, &live_cache, scope, quant, false)
                .unwrap_or_else(|e| panic!("extract {scope:?}/{quant:?}: {e}"));

            // pos_offset = 0
            let v0 =
                verify_bytes(&blob, None, None, &MongrelRequest::default(), &cfg, &policy).unwrap();
            let mut c0 = rt.new_cache(0, false).unwrap();
            let rep0 = hydrate_cache(&sparse_w, &mut c0, &v0).unwrap();
            assert_eq!(rep0.attn_layers, vec![5, 11, 17, 23]);
            assert_eq!(rep0.skipped_swa_layers.len(), 20);
            let (logits0, _, _) = rt
                .prefill_from_offset(&query, doc.len() as u64, &mut c0)
                .unwrap();
            assert_eq!(logits0.len(), ref_logits_0.len());
            let mut max_diff0 = 0.0f32;
            for (&a, &b) in logits0.iter().zip(&ref_logits_0) {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{scope:?}/{quant:?} pos_offset=0 non-finite logit"
                );
                let diff = (a - b).abs();
                if diff > max_diff0 {
                    max_diff0 = diff;
                }
            }
            assert!(
                max_diff0 < 0.25,
                "{scope:?}/{quant:?} pos_offset=0 logit diff {max_diff0}"
            );

            // pos_offset = 4 (RoPE-rebased)
            let v4 = verify_bytes(
                &blob,
                None,
                None,
                &MongrelRequest {
                    pos_offset: sys.len() as u32,
                    captured_origin: Some(0),
                    ..MongrelRequest::default()
                },
                &cfg,
                &policy,
            )
            .unwrap();
            let mut c4 = rt.new_cache(0, false).unwrap();
            rt.prefill_from_offset(&sys, 0, &mut c4).unwrap();
            let rep4 = hydrate_cache(&sparse_w, &mut c4, &v4).unwrap();
            assert_eq!(rep4.attn_layers, vec![5, 11, 17, 23]);
            let (logits4, _, _) = rt
                .prefill_from_offset(&query, (sys.len() + doc.len()) as u64, &mut c4)
                .unwrap();
            assert_eq!(logits4.len(), ref_logits_4.len());
            let mut max_diff4 = 0.0f32;
            for (&a, &b) in logits4.iter().zip(&ref_logits_4) {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{scope:?}/{quant:?} pos_offset=4 non-finite logit"
                );
                let diff = (a - b).abs();
                if diff > max_diff4 {
                    max_diff4 = diff;
                }
            }
            assert!(
                max_diff4 < 0.25,
                "{scope:?}/{quant:?} pos_offset=4 logit diff {max_diff4}"
            );
        }
    }

    // 1b. GenericGlobal extraction on a non-Bolt layer layout ([2, 5] in a 6-layer model).
    let custom_w = TransformerWeights::synthetic_sparse_global_swa(
        256,
        6,
        64,
        128,
        2,
        2,
        32,
        &[2, 5],
        512,
        9001,
    );
    let rt_custom = LuxRuntime::new(custom_w.clone(), photon_cfg());
    let mut custom_cache = rt_custom.new_cache(0, true).unwrap();
    rt_custom
        .prefill_from_offset(&doc, 0, &mut custom_cache)
        .unwrap();
    let custom_blob = extract_mkkv_page(
        &custom_w,
        &custom_cache,
        MongrelKvScope::GenericGlobal,
        KvQuantKind::KInt8VInt4Group32Fwht,
        false,
    )
    .unwrap();
    let custom_v = verify_bytes(
        &custom_blob,
        None,
        None,
        &MongrelRequest::default(),
        &cfg,
        &policy,
    )
    .unwrap();
    let (_, custom_rep) = rt_custom
        .generate_greedy_with_mongrel_kv(&query, 3, &custom_v)
        .unwrap();
    assert_eq!(custom_rep.attn_layers, vec![2, 5]);
    assert_eq!(custom_rep.skipped_swa_layers, vec![0, 1, 3, 4]);

    // 2. scope_id=9 (generic_mla) with layer_quant_id 6 (mla_int4_g32_fwht, hd=512) and
    //    7 (mla_int4_g32_fwht_b512, hd=576): decodes & verifies via v1.2.0 codec, then fails
    //    closed cleanly in check_page_compatibility / hydrate_cache without mutating cache.
    for (quant, hd) in [
        (KvQuantKind::MlaInt4Group32Fwht, 512u16),
        (KvQuantKind::MlaInt4Group32FwhtB512, 576u16),
    ] {
        let k_vals: Vec<f32> = (0..(2 * usize::from(hd)))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
            .collect();
        let (kd, vd, ks, vs) =
            quantize_mkkv_layer_kv(&k_vals, None, MongrelKvScope::GenericMla, quant, 2, 1, hd)
                .unwrap();
        assert!(vd.is_empty() && vs.is_empty());
        let page = MkkvPage {
            scope: MongrelKvScope::GenericMla,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens: 2,
            n_kv_heads: 1,
            is_mixed_v2: true,
            layers: vec![MkkvLayer {
                layer_id: 0,
                head_dim: hd,
                is_global: true,
                quant: Some(quant),
                k_data: kd,
                v_data: vd,
                k_scales_f16: ks,
                v_scales_f16: vs,
            }],
        };
        let blob = encode_mkkv_v2_with_options(&page, false).unwrap();
        let verified =
            verify_bytes(&blob, None, None, &MongrelRequest::default(), &cfg, &policy).unwrap();
        assert!(matches!(
            check_page_compatibility(&sparse_w, &verified),
            Err(MongrelError::UnsupportedArchitecture(_))
        ));
        let mut fresh_cache = rt.new_cache(0, false).unwrap();
        assert!(hydrate_cache(&sparse_w, &mut fresh_cache, &verified).is_err());
        assert_eq!(fresh_cache.seq_len, 0);
        assert!(!fresh_cache.is_mongrel_hydrated());

        // Independent MLA scope vs MLA quant extraction rejections.
        assert!(matches!(
            extract_mkkv_page(
                &sparse_w,
                &live_cache,
                MongrelKvScope::GenericMla,
                KvQuantKind::Bf16,
                false
            ),
            Err(MongrelError::UnsupportedArchitecture(_))
        ));
        assert!(matches!(
            extract_mkkv_page(
                &sparse_w,
                &live_cache,
                MongrelKvScope::Fa5To23GlobalOnly,
                quant,
                false
            ),
            Err(MongrelError::UnsupportedArchitecture(_))
        ));
    }
}

#[test]
fn stat_verified_hydrated_first_fast_path_zero_reread_and_invalidation() {
    use lux_model::mongrelkv::{
        contains_hydrated_page, extract_mhsp_page, extract_mkkv_page, hydrate_cache_from_path,
        MongrelHydratedCache, DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
    };

    assert_eq!(DEFAULT_PATH_META_CACHE_MAX_ENTRIES, 1024);

    let weights = TransformerWeights::synthetic_sparse_global_swa(
        256,
        6,
        64,
        128,
        2,
        2,
        32,
        &[2, 5],
        512,
        9101,
    );
    let rt = LuxRuntime::new(weights.clone(), photon_cfg());
    let doc = [7u32, 13, 19, 29];
    let doc_alt = [11u32, 17, 23, 31, 37];
    let query = [3u32, 5, 8];

    let mut cap_cache = rt.new_cache(0, true).unwrap();
    rt.prefill(&doc, &mut cap_cache).unwrap();
    let page_bytes = extract_mkkv_page(
        &weights,
        &cap_cache,
        MongrelKvScope::GenericGlobal,
        KvQuantKind::Bf16,
        false,
    )
    .unwrap();
    let page_sha = sha256_hex(&page_bytes);
    let page_crc = crc32_ieee(&page_bytes);

    let mut cap_alt = rt.new_cache(0, true).unwrap();
    rt.prefill(&doc_alt, &mut cap_alt).unwrap();
    let page_alt_bytes = extract_mkkv_page(
        &weights,
        &cap_alt,
        MongrelKvScope::GenericGlobal,
        KvQuantKind::Bf16,
        false,
    )
    .unwrap();

    let dir = ScratchDir::new("stat_fast_path");
    let page_path = dir.path().join("warm_page.mkkv");
    let raw_bytes = b"lux-stat-verified-raw-doc-v1".to_vec();
    let hmac_key = vec![0x5Au8; 32];
    let mut manifest = MemoryPageManifest {
        content_hash: sha256_hex(&raw_bytes),
        checksum: compute_combined_page_checksum(&raw_bytes, Some(&page_bytes)),
        valid_from_ts: 1_000,
        valid_to_ts: 2_000,
        ..MemoryPageManifest::default()
    };
    manifest.sign_hmac(&hmac_key).unwrap();
    fs::write(&page_path, &page_bytes).unwrap();
    fs::write(dir.path().join("warm_page.raw"), &raw_bytes).unwrap();
    fs::write(
        dir.path().join("warm_page.manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();

    let mut cfg = MongrelConfig {
        allowed_dirs: vec![dir.path().to_path_buf()],
        ..MongrelConfig::default()
    };
    cfg.policy.require_manifest = true;
    cfg.policy.require_checksum = true;
    cfg.policy.manifest_hmac_key = Some(hmac_key.clone());
    cfg.policy.current_unix_ts = Some(1_500);
    assert!(!cfg.strict_disk_reverify);

    let req_good = MongrelRequest {
        page_path: page_path.clone(),
        pos_offset: 0,
        expected_crc32: Some(page_crc),
        expected_sha256: Some(page_sha.clone()),
        tenant_id: Some("tenant-a".into()),
        ..MongrelRequest::default()
    };

    // 1. Cold load + hydrate populates path_meta, digest_cache, and hydrated_cache.
    let (gen1, rep1) = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 4, &req_good, &cfg)
        .expect("cold stat-verified hydrated-first run");
    let c1 = cfg.cache_stats();
    let h1 = rt.mongrel_hydrated_cache_stats();
    assert_eq!(c1.disk_reads, 1);
    assert_eq!(c1.path_meta_entries, 1);
    assert_eq!(c1.stat_path_hits, 0);
    assert_eq!(h1.hydrated_misses, 1);
    assert_eq!(h1.hydrated_hits, 0);
    assert_eq!(h1.hydrated_entries, 1);

    let probe_cache = rt.new_cache(0, false).unwrap();
    assert!(contains_hydrated_page(
        &weights,
        &probe_cache,
        rt.mongrel_hydrated_cache(),
        &page_sha,
        page_crc,
        PageFormat::Mkkv,
        0,
        0,
        None,
        None,
        None,
    )
    .unwrap());

    // 2. Evict ALL decoded wire pages from host digest_cache to prove hydrated-first hits
    //    hydrated_cache directly with ZERO disk reads and ZERO re-decodes!
    cfg.invalidate_digest_cache();
    assert_eq!(cfg.cache_stats().digest_entries, 0);

    let (gen2, rep2) = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 4, &req_good, &cfg)
        .expect("warm stat-verified hydrated-first hit");
    let c2 = cfg.cache_stats();
    let h2 = rt.mongrel_hydrated_cache_stats();
    assert_eq!(
        c2.disk_reads, 1,
        "warm hydrated hit must perform zero disk reads"
    );
    assert_eq!(c2.stat_path_hits, 1);
    assert_eq!(h2.hydrated_hits, 1);
    assert_eq!(h2.hydrated_misses, 1);
    assert_eq!(gen1.generated_tokens, gen2.generated_tokens);
    assert_eq!(rep1, rep2);

    // 3. Fail-closed caller digest-pin mismatches, HMAC key changes, manifest expiry,
    //    system_prompt / base_fingerprint mismatches, and tenant-salt isolation on warm hits.
    let wrong_sha = format!(
        "{}{}",
        if page_sha.starts_with('0') { "1" } else { "0" },
        &page_sha[1..]
    );
    let req_bad_sha = MongrelRequest {
        expected_sha256: Some(wrong_sha),
        ..req_good.clone()
    };
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_bad_sha, &cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));
    let req_bad_crc = MongrelRequest {
        expected_crc32: Some(page_crc ^ 1),
        ..req_good.clone()
    };
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_bad_crc, &cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));
    let mut expired_cfg = cfg.clone();
    expired_cfg.policy.current_unix_ts = Some(2_500);
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_good, &expired_cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));
    assert_eq!(
        cfg.cache_stats().disk_reads,
        1,
        "pin mismatch and temporal expiry on warm hit must fail closed with zero disk reads"
    );

    // Wrong HMAC key must fail closed (misses path_meta due to policy_static_digest and rejects).
    let mut bad_hmac_cfg = cfg.clone();
    bad_hmac_cfg.policy.manifest_hmac_key = Some(vec![0x99u8; 32]);
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_good, &bad_hmac_cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));

    // Base fingerprint + expected_is_oscar_rv_folded + system_prompt provenance on warm cache hit.
    let prov_dir = ScratchDir::new("stat_provenance");
    let prov_page = prov_dir.path().join("prov.mkkv");
    let sys_prompt = "You are a concise assistant.";
    let sys_sha = sha256_hex(sys_prompt.as_bytes());
    let vo_sha = sha256_hex(b"vo-basis-v2");
    let wrong_vo_sha = sha256_hex(b"wrong-vo-basis");
    let mut prov_manifest = MemoryPageManifest {
        content_hash: sha256_hex(&raw_bytes),
        checksum: compute_combined_page_checksum(&raw_bytes, Some(&page_bytes)),
        valid_from_ts: 1_000,
        valid_to_ts: 2_000,
        system_prompt_sha256: Some(sys_sha.clone()),
        base_fingerprint: Some(BaseFingerprint {
            schema: Some(BASE_FINGERPRINT_SCHEMA_V2.to_string()),
            vo_basis_sha256: Some(vo_sha.clone()),
            is_oscar_rv_folded: Some(true),
            ..BaseFingerprint::default()
        }),
        ..MemoryPageManifest::default()
    };
    prov_manifest.sign_hmac(&hmac_key).unwrap();
    fs::write(&prov_page, &page_bytes).unwrap();
    fs::write(prov_dir.path().join("prov.raw"), &raw_bytes).unwrap();
    fs::write(
        prov_dir.path().join("prov.manifest.json"),
        serde_json::to_vec(&prov_manifest).unwrap(),
    )
    .unwrap();
    let mut prov_cfg = MongrelConfig {
        allowed_dirs: vec![prov_dir.path().to_path_buf()],
        ..MongrelConfig::default()
    };
    prov_cfg.policy.require_manifest = true;
    prov_cfg.policy.require_checksum = true;
    prov_cfg.policy.manifest_hmac_key = Some(hmac_key.clone());
    prov_cfg.policy.current_unix_ts = Some(1_500);
    prov_cfg.policy.expected_is_oscar_rv_folded = Some(true);
    let prov_req_ok = MongrelRequest {
        page_path: prov_page.clone(),
        system_prompt: Some(sys_prompt.into()),
        base_fingerprint: Some(vo_sha),
        tenant_id: Some("tenant-x".into()),
        ..MongrelRequest::default()
    };
    let (_, prov_rep_1) = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 2, &prov_req_ok, &prov_cfg)
        .unwrap();
    prov_cfg.invalidate_digest_cache();
    let (_, prov_rep_2) = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 2, &prov_req_ok, &prov_cfg)
        .unwrap();
    assert_eq!(prov_rep_1.isolation_salt, prov_rep_2.isolation_salt);
    assert_eq!(prov_cfg.cache_stats().disk_reads, 1);

    // Mismatched request base_fingerprint with expected_is_oscar_rv_folded set must fail closed
    // on the warm stat-verified hit without reading disk!
    let prov_req_bad_bfp = MongrelRequest {
        base_fingerprint: Some(wrong_vo_sha),
        ..prov_req_ok.clone()
    };
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &prov_req_bad_bfp, &prov_cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));
    let prov_req_bad_sys = MongrelRequest {
        system_prompt: Some("Different system prompt.".into()),
        ..prov_req_ok.clone()
    };
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &prov_req_bad_sys, &prov_cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));
    assert_eq!(
        prov_cfg.cache_stats().disk_reads,
        1,
        "warm provenance pin rejections must fail closed before reading disk"
    );

    // 4. load_page() itself also uses the stat-verified path-metadata fast path.
    let lp_cfg = MongrelConfig {
        allowed_dirs: vec![dir.path().to_path_buf()],
        policy: cfg.policy.clone(),
        ..MongrelConfig::default()
    };
    let lp1 = load_page(&req_good, &lp_cfg).unwrap();
    let lp2 = load_page(&req_good, &lp_cfg).unwrap();
    assert_eq!(lp1.page_sha256, lp2.page_sha256);
    assert_eq!(lp_cfg.cache_stats().disk_reads, 1);
    assert_eq!(lp_cfg.cache_stats().stat_path_hits, 1);
    assert_eq!(lp_cfg.cache_stats().digest_hits, 1);

    // 5. strict_disk_reverify=true bypasses path_meta and forces full disk re-read on every hit.
    let strict_cfg = MongrelConfig {
        allowed_dirs: vec![dir.path().to_path_buf()],
        policy: cfg.policy.clone(),
        strict_disk_reverify: true,
        ..MongrelConfig::default()
    };
    let _ = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_good, &strict_cfg)
        .unwrap();
    let _ = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_good, &strict_cfg)
        .unwrap();
    let strict_stats = strict_cfg.cache_stats();
    assert_eq!(strict_stats.disk_reads, 2);
    assert_eq!(strict_stats.stat_path_hits, 0);
    assert_eq!(strict_stats.path_meta_entries, 0);

    // 6. Per-tenant invalidation evicts only target tenant while keeping sibling tenant warm,
    //    and distinct tenants produce distinct isolation salts.
    let req_tenant_b = MongrelRequest {
        tenant_id: Some("tenant-b".into()),
        ..req_good.clone()
    };
    let (_, rep_tenant_b) = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_tenant_b, &cfg)
        .unwrap();
    assert_ne!(
        rep1.isolation_salt, rep_tenant_b.isolation_salt,
        "distinct tenants must derive distinct isolation salts"
    );
    let reads_after_b = cfg.cache_stats().disk_reads;
    assert_eq!(reads_after_b, 3);
    cfg.invalidate_path_meta_for_tenant("tenant-b");
    let _ = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_good, &cfg)
        .unwrap();
    assert_eq!(
        cfg.cache_stats().disk_reads,
        reads_after_b,
        "invalidating tenant-b must keep tenant-a stat-verified path warm"
    );

    // 7. Same-size in-place overwrite + mtime restore (same dev/ino/size/mtime, only ctime changes)
    //    MUST detect tampered bytes fail-closed!
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

        let meta_before = fs::metadata(&page_path).unwrap();
        let orig_mtime = meta_before.modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));

        let mut tampered = page_bytes.clone();
        *tampered.last_mut().unwrap() ^= 0x01;
        {
            let mut f = fs::OpenOptions::new()
                .write(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&page_path)
                .unwrap();
            f.write_all(&tampered).unwrap();
            f.sync_all().unwrap();
            f.set_times(fs::FileTimes::new().set_modified(orig_mtime))
                .unwrap();
        }

        let meta_after = fs::metadata(&page_path).unwrap();
        assert_eq!(meta_before.dev(), meta_after.dev());
        assert_eq!(meta_before.ino(), meta_after.ino());
        assert_eq!(meta_before.size(), meta_after.size());
        assert_eq!(meta_before.mtime(), meta_after.mtime());
        assert_eq!(meta_before.mtime_nsec(), meta_after.mtime_nsec());
        assert!(
            meta_before.ctime() != meta_after.ctime()
                || meta_before.ctime_nsec() != meta_after.ctime_nsec(),
            "ctime must advance after in-place overwrite + mtime restore"
        );

        let reads_before = cfg.cache_stats().disk_reads;
        let stale_before = cfg.cache_stats().stat_path_stale_evictions;
        let res = rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_good, &cfg);
        assert!(
            matches!(res, Err(ModelError::MongrelKv(MongrelError::Security(_)))),
            "same-size overwrite with restored mtime must fail closed via ctime check, got {res:?}"
        );
        assert!(cfg.cache_stats().stat_path_stale_evictions > stale_before);
        assert!(cfg.cache_stats().disk_reads > reads_before);

        // Restore original bytes & re-warm.
        fs::write(&page_path, &page_bytes).unwrap();
        let _ = rt
            .generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_good, &cfg)
            .unwrap();
    }

    // 8. Atomic file replacement (rename -> inode + size change) invalidates cache & loads new page.
    let mut alt_manifest = MemoryPageManifest {
        content_hash: sha256_hex(&raw_bytes),
        checksum: compute_combined_page_checksum(&raw_bytes, Some(&page_alt_bytes)),
        valid_from_ts: 1_000,
        valid_to_ts: 2_000,
        ..MemoryPageManifest::default()
    };
    alt_manifest.sign_hmac(&hmac_key).unwrap();
    let tmp_alt = dir.path().join("warm_page.mkkv.tmp");
    fs::write(&tmp_alt, &page_alt_bytes).unwrap();
    fs::rename(&tmp_alt, &page_path).unwrap();
    fs::write(
        dir.path().join("warm_page.manifest.json"),
        serde_json::to_vec(&alt_manifest).unwrap(),
    )
    .unwrap();

    let reads_before_swap = cfg.cache_stats().disk_reads;
    let stale_before_swap = cfg.cache_stats().stat_path_stale_evictions;
    // Old pin must now fail closed.
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_good, &cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));
    assert!(cfg.cache_stats().stat_path_stale_evictions > stale_before_swap);
    assert!(cfg.cache_stats().disk_reads > reads_before_swap);

    // Loading with the new pin succeeds and reflects the replaced 5-token page.
    let req_alt = MongrelRequest {
        page_path: page_path.clone(),
        expected_crc32: Some(crc32_ieee(&page_alt_bytes)),
        expected_sha256: Some(sha256_hex(&page_alt_bytes)),
        tenant_id: Some("tenant-a".into()),
        ..MongrelRequest::default()
    };
    let (_gen_alt, rep_alt) = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_alt, &cfg)
        .unwrap();
    assert_eq!(rep_alt.n_tokens, doc_alt.len() as u32);

    // 9. Sidecar modification alone invalidates cached stat identity fail-closed.
    let reads_before_sidecar = cfg.cache_stats().disk_reads;
    let stale_before_sidecar = cfg.cache_stats().stat_path_stale_evictions;
    fs::write(dir.path().join("warm_page.raw"), b"tampered-raw-sidecar").unwrap();
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_alt, &cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));
    assert!(cfg.cache_stats().stat_path_stale_evictions > stale_before_sidecar);
    assert!(cfg.cache_stats().disk_reads > reads_before_sidecar);

    // 10. Path invalidation clears matching entries across relative and absolute path aliases.
    fs::write(dir.path().join("warm_page.raw"), &raw_bytes).unwrap();
    let req_alt_rel = MongrelRequest {
        page_path: PathBuf::from("warm_page.mkkv"),
        ..req_alt.clone()
    };
    let _ = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_alt_rel, &cfg)
        .unwrap();
    assert!(cfg.cache_stats().path_meta_entries >= 1);
    // Invalidate using the absolute path while the entry was loaded via relative path,
    // and vice versa (loaded via absolute path, invalidated via relative path from any CWD).
    cfg.invalidate_path_meta_for_path(&page_path);
    assert_eq!(cfg.cache_stats().path_meta_entries, 0);
    let _ = rt
        .generate_greedy_with_mongrel_kv_from_path(&query, 2, &req_alt, &cfg)
        .unwrap();
    assert!(cfg.cache_stats().path_meta_entries >= 1);
    cfg.invalidate_path_meta_for_path(Path::new("warm_page.mkkv"));
    assert_eq!(cfg.cache_stats().path_meta_entries, 0);

    // 10b. Live ModelCache layer-map membership is bound into the hydrated cache key so a
    //      hand-mutated subset cache can never poison or silently under-hydrate a full cache.
    let subset_cache_store = MongrelHydratedCache::new();
    let subset_path = dir.path().join("subset_layer_map.mkkv");
    fs::write(&subset_path, &page_bytes).unwrap();
    let subset_cfg = MongrelConfig {
        allowed_dirs: vec![dir.path().to_path_buf()],
        ..MongrelConfig::default()
    };
    let subset_req = MongrelRequest {
        page_path: subset_path,
        ..MongrelRequest::default()
    };
    let mut partial_cache = rt.new_cache(0, false).unwrap();
    partial_cache.full_attn.remove(&5);
    let partial_rep = hydrate_cache_from_path(
        &weights,
        &mut partial_cache,
        &subset_cache_store,
        &subset_req,
        &subset_cfg,
    )
    .unwrap();
    assert_eq!(partial_rep.attn_layers, vec![2]);

    let mut full_cache = rt.new_cache(0, false).unwrap();
    let full_rep = hydrate_cache_from_path(
        &weights,
        &mut full_cache,
        &subset_cache_store,
        &subset_req,
        &subset_cfg,
    )
    .unwrap();
    assert_eq!(
        full_rep.attn_layers,
        vec![2, 5],
        "full cache must never alias hydrated entry staged for a subset ModelCache"
    );
    let FullAttnLayerCache::PhotonSemigroup(ps5) = &full_cache.full_attn[&5] else {
        unreachable!();
    };
    assert_eq!(ps5.total_tokens(), doc.len());

    // 11. Ragged cache mode + RoPE pos_offset > 0 AND MHSP hybrid hydrated-first fast paths.
    let rt_ragged = LuxRuntime::new(weights.clone(), ragged_cfg(BackingFormat::F32, 32));
    let plain_path = dir.path().join("plain_rebased.mkkv");
    fs::write(&plain_path, &page_bytes).unwrap();
    let plain_cfg = MongrelConfig {
        allowed_dirs: vec![dir.path().to_path_buf()],
        ..MongrelConfig::default()
    };
    let sys = [1u32, 2, 3];
    let req_rebased = MongrelRequest {
        page_path: plain_path,
        pos_offset: sys.len() as u32,
        captured_origin: Some(0),
        ..MongrelRequest::default()
    };
    let (rg1, _) = rt_ragged
        .generate_greedy_with_prefilled_and_mongrel_kv_from_path(
            &sys,
            &query,
            3,
            &req_rebased,
            &plain_cfg,
        )
        .unwrap();
    plain_cfg.invalidate_digest_cache();
    let (rg2, _) = rt_ragged
        .generate_greedy_with_prefilled_and_mongrel_kv_from_path(
            &sys,
            &query,
            3,
            &req_rebased,
            &plain_cfg,
        )
        .unwrap();
    assert_eq!(rg1.generated_tokens, rg2.generated_tokens);
    assert_eq!(plain_cfg.cache_stats().disk_reads, 1);
    assert_eq!(plain_cfg.cache_stats().stat_path_hits, 1);
    assert_eq!(rt_ragged.mongrel_hydrated_cache_stats().hydrated_hits, 1);

    // MHSP hybrid (Qwen35Hybrid DeltaNet + Attention) hydrated-first fast path.
    let hybrid_w = TransformerWeights::synthetic_qwen35_hybrid(256, 4, 64, 128, 2, 2, 32, 32, 9202);
    let rt_hyb = LuxRuntime::new(hybrid_w.clone(), photon_cfg());
    let mut hyb_cap = rt_hyb.new_cache(0, true).unwrap();
    rt_hyb.prefill(&doc, &mut hyb_cap).unwrap();
    let mhsp_bytes =
        extract_mhsp_page(&hybrid_w, &hyb_cap, &doc, false, HybridRecurrentQuant::Fp32).unwrap();
    let mhsp_path = dir.path().join("hybrid.mhsp");
    fs::write(&mhsp_path, &mhsp_bytes).unwrap();
    let hyb_cfg = MongrelConfig {
        allowed_dirs: vec![dir.path().to_path_buf()],
        ..MongrelConfig::default()
    };
    let hyb_req = MongrelRequest {
        page_path: mhsp_path,
        ..MongrelRequest::default()
    };
    let hyb_cache_store = MongrelHydratedCache::new();
    let mut c_hyb_1 = rt_hyb.new_cache(0, false).unwrap();
    let r_hyb_1 = hydrate_cache_from_path(
        &hybrid_w,
        &mut c_hyb_1,
        &hyb_cache_store,
        &hyb_req,
        &hyb_cfg,
    )
    .unwrap();
    hyb_cfg.invalidate_digest_cache();
    let mut c_hyb_2 = rt_hyb.new_cache(0, false).unwrap();
    let r_hyb_2 = hydrate_cache_from_path(
        &hybrid_w,
        &mut c_hyb_2,
        &hyb_cache_store,
        &hyb_req,
        &hyb_cfg,
    )
    .unwrap();
    assert_eq!(r_hyb_1, r_hyb_2);
    assert_eq!(hyb_cfg.cache_stats().disk_reads, 1);
    assert_eq!(hyb_cfg.cache_stats().stat_path_hits, 1);
    assert_eq!(hyb_cache_store.stats().hydrated_hits, 1);

    // 12. Bounded LRU entry and byte eviction on MongrelHydratedCache.
    let tiny_hyb_cache = MongrelHydratedCache::with_limits(1, 64 * 1024 * 1024);
    let p_ev1 = dir.path().join("ev1.mkkv");
    let p_ev2 = dir.path().join("ev2.mkkv");
    fs::write(&p_ev1, &page_bytes).unwrap();
    fs::write(&p_ev2, &page_alt_bytes).unwrap();
    let ev_cfg = MongrelConfig {
        allowed_dirs: vec![dir.path().to_path_buf()],
        ..MongrelConfig::default()
    };
    let mut c_ev1 = rt.new_cache(0, false).unwrap();
    hydrate_cache_from_path(
        &weights,
        &mut c_ev1,
        &tiny_hyb_cache,
        &MongrelRequest {
            page_path: p_ev1,
            ..MongrelRequest::default()
        },
        &ev_cfg,
    )
    .unwrap();
    let mut c_ev2 = rt.new_cache(0, false).unwrap();
    hydrate_cache_from_path(
        &weights,
        &mut c_ev2,
        &tiny_hyb_cache,
        &MongrelRequest {
            page_path: p_ev2,
            ..MongrelRequest::default()
        },
        &ev_cfg,
    )
    .unwrap();
    let ev_stats = tiny_hyb_cache.stats();
    assert_eq!(ev_stats.hydrated_entries, 1);
    assert_eq!(ev_stats.hydrated_evictions, 1);
    assert!(ev_stats.hydrated_bytes > 0);
}

#[test]
fn stat_verified_fast_path_rejects_unsafe_files_fail_closed() {
    use lux_model::mongrelkv::extract_mkkv_page;

    let weights = TransformerWeights::synthetic_sparse_global_swa(
        256,
        6,
        64,
        128,
        2,
        2,
        32,
        &[2, 5],
        512,
        9303,
    );
    let rt = LuxRuntime::new(weights.clone(), photon_cfg());
    let doc = [7u32, 13, 19];
    let query = [3u32, 5];
    let mut cap_cache = rt.new_cache(0, true).unwrap();
    rt.prefill(&doc, &mut cap_cache).unwrap();
    let page_bytes = extract_mkkv_page(
        &weights,
        &cap_cache,
        MongrelKvScope::GenericGlobal,
        KvQuantKind::Bf16,
        false,
    )
    .unwrap();

    let allowed = ScratchDir::new("stat_unsafe_allowed");
    let outside = ScratchDir::new("stat_unsafe_outside");
    let real_page = allowed.path().join("real.mkkv");
    let outside_page = outside.path().join("outside.mkkv");
    fs::write(&real_page, &page_bytes).unwrap();
    fs::write(&outside_page, &page_bytes).unwrap();

    let cfg = MongrelConfig {
        allowed_dirs: vec![allowed.path().to_path_buf()],
        ..MongrelConfig::default()
    };

    // 1. Escaping relative path (`..`) and absolute path outside allowed_dirs fail closed.
    let escape_req = MongrelRequest {
        page_path: PathBuf::from("../outside.mkkv"),
        ..MongrelRequest::default()
    };
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &escape_req, &cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));
    let outside_req = MongrelRequest {
        page_path: outside_page.clone(),
        ..MongrelRequest::default()
    };
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &outside_req, &cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));

    // 2. Directory passed as page_path must fail closed (not S_ISREG).
    let sub_dir = allowed.path().join("subdir_not_file");
    fs::create_dir(&sub_dir).unwrap();
    let dir_req = MongrelRequest {
        page_path: sub_dir.clone(),
        ..MongrelRequest::default()
    };
    assert!(matches!(
        rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &dir_req, &cfg),
        Err(ModelError::MongrelKv(MongrelError::Security(_)))
    ));

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        // 3. Leaf symlink (inside and outside targets) + dangling symlink fail closed.
        let sym_in = allowed.path().join("sym_in.mkkv");
        symlink(&real_page, &sym_in).unwrap();
        let sym_out = allowed.path().join("sym_out.mkkv");
        symlink(&outside_page, &sym_out).unwrap();
        let sym_dangling = allowed.path().join("sym_dangling.mkkv");
        symlink(allowed.path().join("nonexistent.mkkv"), &sym_dangling).unwrap();
        for p in [&sym_in, &sym_out, &sym_dangling] {
            let req = MongrelRequest {
                page_path: p.clone(),
                ..MongrelRequest::default()
            };
            assert!(
                matches!(
                    rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &req, &cfg),
                    Err(ModelError::MongrelKv(MongrelError::Security(_)))
                ),
                "symlink leaf {} must fail closed",
                p.display()
            );
        }

        // 4. Intermediate directory symlink fails closed.
        let real_sub = allowed.path().join("real_sub");
        fs::create_dir(&real_sub).unwrap();
        fs::write(real_sub.join("inner.mkkv"), &page_bytes).unwrap();
        let sym_dir = allowed.path().join("sym_sub");
        symlink(&real_sub, &sym_dir).unwrap();
        let sym_dir_req = MongrelRequest {
            page_path: sym_dir.join("inner.mkkv"),
            ..MongrelRequest::default()
        };
        assert!(matches!(
            rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &sym_dir_req, &cfg),
            Err(ModelError::MongrelKv(MongrelError::Security(_)))
        ));

        // 5. Symlinked sidecar (.raw or .manifest.json) fails closed even if page is a regular file.
        let page_with_sym_raw = allowed.path().join("with_sym_raw.mkkv");
        fs::write(&page_with_sym_raw, &page_bytes).unwrap();
        symlink(&outside_page, allowed.path().join("with_sym_raw.raw")).unwrap();
        let sym_raw_req = MongrelRequest {
            page_path: page_with_sym_raw,
            ..MongrelRequest::default()
        };
        assert!(matches!(
            rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &sym_raw_req, &cfg),
            Err(ModelError::MongrelKv(MongrelError::Security(_)))
        ));

        let page_with_sym_man = allowed.path().join("with_sym_man.mkkv");
        fs::write(&page_with_sym_man, &page_bytes).unwrap();
        symlink(
            &outside_page,
            allowed.path().join("with_sym_man.manifest.json"),
        )
        .unwrap();
        let sym_man_req = MongrelRequest {
            page_path: page_with_sym_man,
            ..MongrelRequest::default()
        };
        assert!(matches!(
            rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &sym_man_req, &cfg),
            Err(ModelError::MongrelKv(MongrelError::Security(_)))
        ));

        // 6. Replacing a previously warm cached regular file with a symlink MUST fail closed
        //    on the next call (never serve cached hydrated state!).
        let swap_target = allowed.path().join("swap_to_sym.mkkv");
        fs::write(&swap_target, &page_bytes).unwrap();
        let swap_req = MongrelRequest {
            page_path: swap_target.clone(),
            ..MongrelRequest::default()
        };
        let _ = rt
            .generate_greedy_with_mongrel_kv_from_path(&query, 2, &swap_req, &cfg)
            .unwrap();
        fs::remove_file(&swap_target).unwrap();
        symlink(&real_page, &swap_target).unwrap();
        assert!(matches!(
            rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &swap_req, &cfg),
            Err(ModelError::MongrelKv(MongrelError::Security(_)))
        ));

        // 7. FIFO (named pipe) must fail closed immediately without blocking (O_NONBLOCK + S_ISREG).
        let fifo_path = allowed.path().join("named_pipe.mkkv");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("mkfifo should be available on unix");
        assert!(status.success(), "mkfifo failed");
        let fifo_req = MongrelRequest {
            page_path: fifo_path,
            ..MongrelRequest::default()
        };
        assert!(matches!(
            rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &fifo_req, &cfg),
            Err(ModelError::MongrelKv(MongrelError::Security(_)))
        ));

        // 8. Unix domain socket must fail closed (not S_ISREG).
        let sock_path = allowed.path().join("sock_not_file.mkkv");
        let _listener = std::os::unix::net::UnixListener::bind(&sock_path).unwrap();
        let sock_req = MongrelRequest {
            page_path: sock_path,
            ..MongrelRequest::default()
        };
        assert!(matches!(
            rt.generate_greedy_with_mongrel_kv_from_path(&query, 2, &sock_req, &cfg),
            Err(ModelError::MongrelKv(MongrelError::Security(_)))
        ));
    }
}
