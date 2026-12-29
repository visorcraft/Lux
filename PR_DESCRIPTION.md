# Add MongrelKV v1/v2 Sparse Attention KV and Hybrid Recurrent-State Hydration

## Summary

Adds opt-in, fail-closed **MongrelKV** (`MKKV` v1/v2 and Qwen4/Qwen3.5 `MHSP` v1/v2, with fail-closed `CHSP` decoding) support to Lux v1.0 across `lux-model`, `lux-giant`, and `lux-cli`, consuming the canonical `mongrelkv` Rust crate directly with **zero duplicated wire codec**, **zero `unsafe` code** (`#![forbid(unsafe_code)]` preserved in `lux-model`, `lux-giant`, and `lux-cli`), and **zero modifications** to the Aeneas/Lean4-verified `lux-verified-core`, `formal/`, or `src/photon_r/` files.

> **Upstream dependency note:** For local workspace integration testing, root `Cargo.toml` references `mongrelkv = { path = "../mongrelkv/rust" }`. Before merging upstream, switch this entry to the canonical repository:
> ```toml
> mongrelkv = { git = "https://github.com/VisorCraft/MongrelKV" }
> ```

---

## Architecture & Changes

1. **Canonical codec & fail-closed hydration (`crates/lux-model/src/mongrelkv.rs`, `src/lib.rs`, `src/forward.rs`, `src/runtime.rs`)**
   - Re-exports the canonical `mongrelkv` crate (`pub use mongrelkv as codec;`) — zero duplicated binary decoders, dequantizers, CRC32/SHA-256/HMAC routines, or RoPE delta tables.
   - Confined bundle loader (`load_page`) uses canonical `mongrelkv::read_confined_page_bundle` (single pinned parent directory descriptor, `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, bounded regular-file I/O, traversal/symlink/FIFO rejection) to load the page alongside `.manifest.json` and `.raw` sidecars.
   - Strict `spec/SECURITY.md` policy enforcement:
     - **Disabled by default**: fails closed (`MongrelError::Disabled`) unless at least one real non-symlink `--enable-mongrel-kv-dir` directory is configured.
     - Enforces IEEE CRC32, SHA-256, RFC 2104 HMAC-SHA256 (with safe POSIX `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, `S_ISREG`, owner-UID, `0600` permission, `<= 4096` B key file loading via `read_hmac_key_file`), combined `.raw` + page checksum binding, `system_prompt` / `system_prompt_sha256` binding (failing closed whenever a manifest binds `system_prompt_sha256` and the caller omits it), local `<model_dir>/mindfall_base_fingerprint.json` auto-verification (rejecting symlinks and policy conflicts), and mandatory manifest provenance whenever explicit per-request `base_fingerprint` or `system_prompt_sha256` pins are supplied.
     - Normative §5 prefix-cache isolation salt (`try_compute_prefix_cache_isolation_salt`) recorded on `ModelCache::mongrel_isolation_salt`.
   - Lock-free pre-flight compatibility validation (`check_page_compatibility`) + two-phase atomic cache hydration (`hydrate_cache`):
     - **Sparse global-only and SWA `MKKV` v1/v2 (`fa_5_11_17_23` / `l23q8_restq4` / `fa_plus_22` / `full_0_23`)**: Allows local-SWA-tagged layers (`!pl.is_global`) only at `delta_pos == 0` for `fa_plus_22` or complete SWA coverage and rejects SWA RoPE rebasing at `delta_pos != 0` (`spec/MKKV-v2.md` §6), enforces 100% global `FullAttention` layer coverage while leaving unpopulated `SlidingAttention` layers strictly untouched with zero phantom slots and sliding-window budget validation (`spec/MKKV-v2.md` §7), supports BF16 / INT8-G32 / INT4-G32 / mixed v2 dequantization, finiteness validation, optional FP64-accumulated NeoX RoPE position rebasing (`PartialRopeDeltaTable`, forbidden on YaRN-scaled models and rejecting non-NeoX `rope_style`), and layout hydration into **both** `PhotonSemigroupLayerCache` (post-RoPE `f32`) and `RaggedKVCache` (exact `f64` inverse-RoPE pre-RoPE reconstruction via `apply_rope_partial(-pos)`).
     - **`MHSP` v1/v2 (`Qwen35Hybrid`)**: Arbitrary non-ascending layer-table order support, `F16`/`Q8_0` full-attention KV hydration into both `PhotonSemigroup` and `Ragged` caches, canonical GDN recurrent state transpose `[NV, DV, DK] -> [NV, DK, DV]`, and causal conv1d tap hydration `[dconv - 1, conv_dim] -> [conv_dim, conv_kernel_size]` (leaving expired `st[c, 0] = 0.0`). Fails closed on `has_mtp != 0`, `hc != 1`, `enable_thinking != 0`, stateful `ple_conv`, QSA sparse `indexer`, non-zero `pos_offset`/`captured_origin`, or out-of-range `tok_hist`.
     - **Fail-closed unsupported architectures**: `CHSP` (Mamba-2 SSM), `Qwen38FlashNext`, `Inkling2LoopMoE`, `DeepSeekMLA`, looped/MoE/SWA/MLA/QSA models, and cross-family mismatches (`MKKV` on hybrid, `MHSP` on dense) all fail closed with `MongrelError::UnsupportedArchitecture` before mutating cache state.
     - **Runtime & rollback invariants**: `LuxRuntime::generate_greedy_with_mongrel_kv` and `generate_greedy_with_prefilled_and_mongrel_kv` validate prefix length and overflow-checked total context budget up front, allocate an isolated cache, run single-token greedy decode (never speculative drafting on hydrated slots), reject double-hydration, and guard `ModelCache::rollback_tokens` against truncating into `mongrel_prefix_len`.

2. **Salted prefix-cache isolation (`crates/lux-giant/src/kv_stream.rs`)**
   - Adds `escape_standard_salt`, `hash_tokens_salted_digest`, `put_salted`, and `lookup_longest_prefix_salted` on `MessageBoundaryCache`, escaping any standard caller salt starting with `"mongrelkv:"` to `"standard:mongrelkv:"` via canonical `mongrelkv::escape_standard_cache_salt`.

3. **Opt-in CLI integration (`crates/lux-cli/src/lib.rs`)**
   - Extends `lux gguf-run` with `--model-arch <qwen35-hybrid|qwen25-dense|sparse-global-swa>` (defaulting to `qwen35-hybrid`) and opt-in `--enable-mongrel-kv-dir` / `--mongrel-kv-*` flags (`--mongrel-kv-page`, `--mongrel-kv-prefix-prompt`, `--mongrel-kv-pos-offset`, `--mongrel-kv-captured-origin`, checksum/fingerprint/manifest/HMAC/system-prompt/RoPE/tenant flags).
   - Preserves the CPU-default `--confirm-gpu` safety guard before any GGUF or MongrelKV I/O, eagerly validates all policy flags and rejects orphan per-page flags or conflicting HMAC/folded-RV options, and emits the `"mongrel_kv"` JSON telemetry block only when a page is hydrated.

---

## Zero-Overhead-When-Disabled Guarantee

When `--enable-mongrel-kv-dir` is omitted (the default):
- All `--mongrel-kv-*` flags fail closed immediately.
- `lux gguf-run` executes the exact existing `LuxRuntime::generate_greedy` path with zero extra allocations, zero filesystem calls, and byte-identical JSON output.
- Standard `MessageBoundaryCache::put` / `lookup_longest_prefix` behavior is completely unchanged.

---

## Verification & Scope

Tested on **Linux x86_64 (CPU-only)** with `RUSTUP_TOOLCHAIN=stable`:

- **Clippy (`0 warnings` across all touched crates and test targets):**
  ```bash
  cargo clippy --no-deps --all-targets -p lux-giant -p lux-model -p lux-cli -- -D warnings -A clippy::chunks-exact-to-as-chunks
  ```
- **Formatting:**
  ```bash
  rustfmt --check --edition 2021 \
    crates/lux-model/src/mongrelkv.rs crates/lux-model/tests/mongrelkv_tests.rs \
    crates/lux-model/src/lib.rs crates/lux-model/src/forward.rs crates/lux-model/src/runtime.rs \
    crates/lux-giant/src/kv_stream.rs crates/lux-cli/src/lib.rs crates/lux-cli/tests/cli_tests.rs
  ```
- **Full CPU workspace test suite (`cargo test --workspace --exclude lux-cuda` — ALL PASS):**
  - `lux-model` integration tests (`tests/mongrelkv_tests.rs`, **5/5 PASS**):
    - `sparse_global_mkkv_parity_photon_and_ragged`: 24-layer sparse global+SWA (`FullAttention` on `{5, 11, 17, 23}`, 20 untouched `SlidingAttention` layers) `MKKV` v1 (`Bf16`, `Int8Group32`, `Int4Group32`) and mixed v2 (`l23q8_restq4`) parity across `PhotonSemigroup`, `Ragged(F32)`, and `Ragged(K8V4)`.
    - `sparse_global_mkkv_pos_offset_rope_rebase_both_caches`: `pos_offset = 4`, `captured_origin = 0` FP64 RoPE rebasing parity (`PhotonSemigroup` vs `Ragged(F32)` max logit diff `< 2e-3`, identical greedy tokens, 20 untouched SWA layers), non-NeoX `rope_style` rejection, SWA `sliding_window` overflow rejection, YaRN rebasing rejection, and all 3 `RopeStyle` dot-product invariants.
    - `qwen35_hybrid_mhsp_parity_photon_and_ragged`: `Qwen35Hybrid` (`head_dim = 32`) `MHSP` v1 FP32 (`F16` KV), v2 `Int8Group32` (`Q8_0` KV), and v2 `Bf16` (`F16` KV) with **reversed layer-table order** and verified asymmetric GDN state transpose across both `PhotonSemigroup` and `Ragged(F32)`.
    - `chsp_cross_family_fail_closed_and_atomic_rollback`: `CHSP` fail-closed decode+rejection, local-SWA `MKKV` (`is_global = false`) rejection at both `delta_pos == 0` and `delta_pos != 0`, cross-family rejection, `has_mtp`/`enable_thinking`/`indexer`/OOB `tok_hist`/Looped/MoE/MLA rejection, bit-for-bit untouched rollback, double-hydration rejection, and `rollback_tokens` prefix guard.
    - `security_hardening_and_official_conformance_vectors`: disabled-by-default, traversal/NUL/symlink/`mkfifo`, `0644` vs `0600` & symlinked HMAC key file, `mindfall_base_fingerprint.json` auto-load & conflict/symlink rejection, manifest-less pin rejection, omitted system prompt on `system_prompt_sha256`-bound manifest rejection, signed HMAC + combined `.raw` checksum + `system_prompt`, and full official `conformance/vectors.json` (**11** positive, **33** negative, **3** RoPE, `bound_bundle`, `cache_salt_golden`, `hmac_golden` compact+pretty, **8** `negative_security`).
  - `lux-giant` (**18/18 PASS**): includes `message_boundary_cache_salted_isolation_and_spoof_escape`.
  - `lux-cli` (**3/3 unit + 8/8 E2E binary tests PASS**): compiled `lux gguf-run` with real signed `MHSP` v2 + `0600` HMAC key + `mindfall_base_fingerprint.json` on `ragged` and `photon`, real sparse global-only `MKKV` v2 (`fa_5_11_17_23` `l23q8_restq4`) with `pos_offset = 4` RoPE rebasing and 20 untouched SWA layers, plus negative security and `--confirm-gpu` guard tests.
  - All existing `lux-verified-core` (42/42), `lux-math` (28/28 + 2/2 Lean vectors), `lux-kv`, `lux-model` (21/21), `lux-calibrate` (8/8), and `lux-bench` (4/4) tests pass unchanged.

### Untested Scope
- `crates/lux-cuda` (`--exclude lux-cuda`) was not modified or compiled/tested in this PR; MongrelKV hydration is currently implemented for Lux's pure-Rust CPU runtime (`PhotonSemigroup` and `Ragged` caches).
