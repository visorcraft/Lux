//! MongrelKV v1/v2 binary page loading, cryptographic verification, and atomic
//! KV / Gated DeltaNet state hydration for Lux v1.0.
//!
//! Consumes the canonical `mongrelkv` Rust crate directly (zero duplicated wire codec,
//! dequantizers, RoPE tables, or manifest/HMAC/salt verification logic) while preserving
//! `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use mongrelkv as codec;

use lux_math::rope::apply_rope_partial;
use mongrelkv::security::{
    constant_time_eq, crc32_ieee, escape_standard_cache_salt, parse_hex_32, parse_manifest_json,
    read_base_fingerprint_file, sha256_hex, try_compute_prefix_cache_isolation_salt,
    verify_page_security, BASE_FINGERPRINT_FILENAME,
};
use mongrelkv::{
    decode_mkkv_with_options, dequantize_hybrid_kv_to_f32, dequantize_mkkv_layer_with_scope_to_f32,
    encode_mkkv_v1_with_options, encode_mkkv_v2_with_options, expected_layer_kv_lengths,
    quantize_f32_to_f16_bytes, quantize_f32_to_q8_0_bytes, quantize_mkkv_layer_kv,
    resolve_max_mkkv_blob_bytes, CascadeStatePage, HybridEnvelope, HybridFamily,
    HybridRecurrentQuant, KvQuantKind, MemoryPageManifest, MkkvLayer, MkkvPage, MongrelKvScope,
    PageFormat, PageSecurityPolicy, PartialRopeDeltaTable, Qwen4GdnState, Qwen4Header, Qwen4KvType,
    Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage, RopeStyle, MHSP_KV_TYPE_F16, MHSP_KV_TYPE_Q8_0,
    MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_MTP, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN, MHSP_PRESENCE_KV, MKKV_MAX_GENERIC_LAYERS,
};

use crate::forward::{FullAttnLayerCache, LayerAttnWeights, ModelCache, TransformerWeights};
use crate::mongrelkv_cache::{
    compute_allowed_dirs_digest, compute_model_compat_digest, compute_policy_static_digest,
    detect_cache_kv_mode, env_flag_truthy, estimate_digest_entry_bytes,
    materialize_verified_page_from_digest, open_and_stat_confined_bundle,
    read_confined_bundle_atomic, resolve_request_provenance, validate_cached_meta_for_request,
    verify_statted_bundle_unchanged, CachedHydratedPage, CachedStagedDeltaNet, CachedStagedKv,
    HydratedCacheKey, PathMetaCacheEntry, PathMetaKey, StattedConfinedBundle,
    VerificationDigestKey, VerifiedDigestCacheEntry,
};
use crate::profile::{ArchKind, LayerKind};
use crate::ModelError;

pub use crate::mongrelkv_cache::{
    BundleStatIdentity, FileStatIdentity, MongrelCacheHandle, MongrelCacheStats,
    MongrelHydratedCache, MongrelHydratedCacheStats, DEFAULT_DIGEST_CACHE_MAX_BYTES,
    DEFAULT_DIGEST_CACHE_MAX_ENTRIES, DEFAULT_HYDRATED_CACHE_MAX_BYTES,
    DEFAULT_HYDRATED_CACHE_MAX_ENTRIES, DEFAULT_PATH_META_CACHE_MAX_BYTES,
    DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
};

/// Canonical wire scope ID for architecture-agnostic global-only MKKV pages (`"generic_global"`).
pub const MKKV_SCOPE_ID_GENERIC_GLOBAL: u8 = 8;
/// Canonical wire scope ID for K-only 1-plane MLA latent MKKV pages (`"generic_mla"`).
pub const MKKV_SCOPE_ID_GENERIC_MLA: u8 = 9;

/// Fail-closed error taxonomy for MongrelKV operations inside Lux.
#[derive(Debug)]
pub enum MongrelError {
    Disabled,
    Codec(mongrelkv::Error),
    Security(String),
    Validation(String),
    Geometry(String),
    UnsupportedArchitecture(String),
    Runtime(String),
}

impl From<mongrelkv::Error> for MongrelError {
    fn from(err: mongrelkv::Error) -> Self {
        match err {
            mongrelkv::Error::Security(msg) => Self::Security(msg),
            other => Self::Codec(other),
        }
    }
}

impl fmt::Display for MongrelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => {
                write!(
                    f,
                    "mongrel_kv disabled: no --enable-mongrel-kv-dir configured"
                )
            }
            Self::Codec(e) => write!(f, "mongrel_kv codec error: {e}"),
            Self::Security(msg) => write!(f, "mongrel_kv security error: {msg}"),
            Self::Validation(msg) => write!(f, "mongrel_kv validation error: {msg}"),
            Self::Geometry(msg) => write!(f, "mongrel_kv geometry mismatch: {msg}"),
            Self::UnsupportedArchitecture(msg) => {
                write!(f, "mongrel_kv unsupported architecture: {msg}")
            }
            Self::Runtime(msg) => write!(f, "mongrel_kv runtime error: {msg}"),
        }
    }
}

impl std::error::Error for MongrelError {}

/// Process-wide MongrelKV security & RoPE policy (disabled by default).
#[derive(Clone, Debug, Default)]
pub struct MongrelConfig {
    pub allowed_dirs: Vec<PathBuf>,
    pub policy: PageSecurityPolicy,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<u32>,
    pub rope_style: Option<RopeStyle>,
    /// Opt-in escape hatch (`false` by default) that bypasses the TOCTOU-safe stat-verified
    /// path-metadata fast path and forces a full confined disk re-read and re-hash on every hit.
    /// Also enabled when `LUX_MONGREL_KV_STRICT_DISK_REVERIFY` or
    /// `MONGRELKV_STRICT_DISK_REVERIFY` is set to a truthy value (`1`/`true`/`yes`/`on`).
    pub strict_disk_reverify: bool,
    /// Shared handle to bounded true-LRU digest and stat-verified path-metadata caches.
    pub caches: MongrelCacheHandle,
}

impl MongrelConfig {
    /// Returns `true` only when at least one allowed page root is explicitly configured.
    pub fn enabled(&self) -> bool {
        !self.allowed_dirs.is_empty()
    }

    /// Returns `true` when strict full-disk re-read + re-hash verification is enabled via
    /// config or the `LUX_MONGREL_KV_STRICT_DISK_REVERIFY` /
    /// `MONGRELKV_STRICT_DISK_REVERIFY` environment escape hatch.
    pub fn effective_strict_disk_reverify(&self) -> bool {
        self.strict_disk_reverify
            || env_flag_truthy("LUX_MONGREL_KV_STRICT_DISK_REVERIFY")
            || env_flag_truthy("MONGRELKV_STRICT_DISK_REVERIFY")
    }

    /// Returns live hit/miss/eviction/read counters for verification and stat-verified caches.
    pub fn cache_stats(&self) -> MongrelCacheStats {
        self.caches.inner.stats()
    }

    /// Clears all entries in the bounded verified-page digest cache.
    pub fn invalidate_digest_cache(&self) {
        self.caches.inner.invalidate_digest_cache();
    }

    /// Clears all entries in the bounded stat-verified path-metadata cache.
    pub fn invalidate_path_meta_cache(&self) {
        self.caches.inner.invalidate_path_meta();
    }

    /// Evicts stat-verified path-metadata entries referencing `path` (matching raw, relative,
    /// resolved, and canonical path aliases across `self.allowed_dirs`).
    pub fn invalidate_path_meta_for_path(&self, path: &Path) {
        self.caches
            .inner
            .invalidate_path_meta_for_path(path, &self.allowed_dirs);
    }

    /// Evicts stat-verified path-metadata entries belonging to `tenant_id`, keeping other tenants warm.
    pub fn invalidate_path_meta_for_tenant(&self, tenant_id: &str) {
        self.caches.inner.invalidate_path_meta_for_tenant(tenant_id);
    }

    /// Clears both the verified-page digest cache and the stat-verified path-metadata cache.
    pub fn invalidate_all_caches(&self) {
        self.caches.inner.invalidate_path_meta();
        self.caches.inner.invalidate_digest_cache();
    }

    /// Loads `<model_dir>/mindfall_base_fingerprint.json` if present (rejecting symlinks and
    /// conflicts with existing CLI/policy settings).
    pub fn apply_model_dir_base_fingerprint(
        &mut self,
        model_path: &Path,
    ) -> Result<bool, MongrelError> {
        let dir = if model_path.is_file() {
            model_path.parent().unwrap_or(model_path)
        } else {
            model_path
        };
        let fp_path = dir.join(BASE_FINGERPRINT_FILENAME);
        let Ok(lmeta) = fs::symlink_metadata(&fp_path) else {
            return Ok(false);
        };
        if lmeta.file_type().is_symlink() {
            return Err(MongrelError::Security(format!(
                "refusing symlinked {}",
                fp_path.display()
            )));
        }
        let fp = read_base_fingerprint_file(&fp_path)?;
        if let Some(vo) = fp.vo_basis_sha256 {
            if let Some(ref existing) = self.policy.expected_base_fingerprint {
                if !eq_hex_ct(existing, &vo) {
                    return Err(MongrelError::Security(
                        "expected_base_fingerprint conflicts with model mindfall_base_fingerprint.json"
                            .into(),
                    ));
                }
            }
            self.policy.expected_base_fingerprint = Some(vo);
        }
        if let Some(folded) = fp.is_oscar_rv_folded {
            if let Some(existing) = self.policy.expected_is_oscar_rv_folded {
                if existing != folded {
                    return Err(MongrelError::Security(
                        "expected_is_oscar_rv_folded conflicts with model mindfall_base_fingerprint.json"
                            .into(),
                    ));
                }
            }
            self.policy.expected_is_oscar_rv_folded = Some(folded);
        }
        Ok(true)
    }
}

/// Untrusted per-request MongrelKV hydration parameters.
#[derive(Clone, Debug, Default)]
pub struct MongrelRequest {
    pub page_path: PathBuf,
    pub pos_offset: u32,
    pub captured_origin: Option<u32>,
    pub expected_crc32: Option<u32>,
    pub expected_sha256: Option<String>,
    /// Optional raw system prompt text (hashed to SHA-256 and bound against manifest/request).
    pub system_prompt: Option<String>,
    pub system_prompt_sha256: Option<String>,
    pub base_fingerprint: Option<String>,
    pub tenant_id: Option<String>,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<u32>,
    pub rope_style: Option<RopeStyle>,
}

/// Decoded payload carried inside a cryptographically verified page.
#[derive(Clone, Debug)]
pub enum MongrelPayload {
    Mkkv(MkkvPage),
    Mhsp(Qwen4StatePage),
    Chsp(CascadeStatePage),
}

/// Verified, immutable MongrelKV page ready for compatibility check & atomic hydration.
#[derive(Clone, Debug)]
pub struct VerifiedMongrelPage {
    pub format: PageFormat,
    pub page_sha256: String,
    pub isolation_salt: String,
    pub pos_offset: u32,
    pub captured_origin: u32,
    pub n_tokens: u32,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<u32>,
    pub rope_style: Option<RopeStyle>,
    pub manifest: Option<MemoryPageManifest>,
    pub payload: MongrelPayload,
}

impl VerifiedMongrelPage {
    /// Returns `pos_offset + n_tokens` (checked).
    pub fn end_pos(&self) -> Result<usize, MongrelError> {
        (self.pos_offset as usize)
            .checked_add(self.n_tokens as usize)
            .ok_or_else(|| MongrelError::Validation("pos_offset + n_tokens overflow".into()))
    }
}

/// Summary of layers hydrated atomically into one [`ModelCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HydrationReport {
    pub format: PageFormat,
    pub n_tokens: u32,
    pub pos_offset: u32,
    pub attn_layers: Vec<usize>,
    pub skipped_swa_layers: Vec<usize>,
    pub deltanet_layers: Vec<usize>,
    pub isolation_salt: String,
}

/// Escapes standard caller cache salts beginning with `mongrelkv:`.
pub fn escape_cache_salt(salt: &str) -> String {
    escape_standard_cache_salt(salt)
}

/// Parses a rotary pairing style name.
pub fn parse_rope_style(raw: &str) -> Result<RopeStyle, MongrelError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "gemma4" | "gemma4_proportional" | "proportional" => Ok(RopeStyle::Gemma4Proportional),
        "neox" | "halves" => Ok(RopeStyle::NeoX),
        "norm" | "adjacent" | "interleaved" => Ok(RopeStyle::Norm),
        other => Err(MongrelError::Validation(format!(
            "unknown mongrel_kv rope_style '{other}'"
        ))),
    }
}

/// Decodes a non-empty even-length hexadecimal string.
pub fn decode_hex(hex: &str, label: &str) -> Result<Vec<u8>, MongrelError> {
    let s = hex.trim();
    if s.is_empty() || !s.len().is_multiple_of(2) {
        return Err(MongrelError::Security(format!(
            "{label} must be non-empty even-length hex"
        )));
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let hi = nibble(bytes[i])
            .ok_or_else(|| MongrelError::Security(format!("{label} has non-hex char")))?;
        let lo = nibble(bytes[i + 1])
            .ok_or_else(|| MongrelError::Security(format!("{label} has non-hex char")))?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

const fn nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn eq_hex_ct(a: &str, b: &str) -> bool {
    let a = a.trim().to_ascii_lowercase();
    let b = b.trim().to_ascii_lowercase();
    constant_time_eq(a.as_bytes(), b.as_bytes())
}

/// Reads an HMAC hex key file with POSIX `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, regular-file,
/// owner-UID (Linux), `0600` permission, and `<= 4096` byte enforcement (zero `unsafe`).
pub fn read_hmac_key_file(path: &Path, label: &str) -> Result<Vec<u8>, MongrelError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        let mut opts = fs::OpenOptions::new();
        opts.read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
        let file = opts
            .open(path)
            .map_err(|e| MongrelError::Security(format!("{label}: {e}")))?;
        let meta = file
            .metadata()
            .map_err(|e| MongrelError::Security(format!("{label}: {e}")))?;
        if !meta.file_type().is_file() {
            return Err(MongrelError::Security(format!(
                "{label} must be a regular file"
            )));
        }
        #[cfg(target_os = "linux")]
        {
            let self_uid = fs::metadata("/proc/self")
                .map_err(|e| {
                    MongrelError::Security(format!("{label}: cannot read /proc/self: {e}"))
                })?
                .uid();
            if meta.uid() != self_uid {
                return Err(MongrelError::Security(format!(
                    "{label} must be owned by the current user"
                )));
            }
        }
        if (meta.mode() & 0o077) != 0 {
            return Err(MongrelError::Security(format!(
                "{label} permissions must not grant group or other access (require 0600)"
            )));
        }
        if meta.len() > 4096 {
            return Err(MongrelError::Security(format!(
                "{label} exceeds 4096-byte limit"
            )));
        }
        let mut text = String::new();
        file.take(4097)
            .read_to_string(&mut text)
            .map_err(|e| MongrelError::Security(format!("{label}: {e}")))?;
        if text.len() > 4096 {
            return Err(MongrelError::Security(format!(
                "{label} exceeds 4096-byte limit"
            )));
        }
        decode_hex(text.trim(), label)
    }
    #[cfg(not(unix))]
    {
        let text = fs::read_to_string(path)
            .map_err(|e| MongrelError::Security(format!("{label}: {e}")))?;
        if text.len() > 4096 {
            return Err(MongrelError::Security(format!(
                "{label} exceeds 4096-byte limit"
            )));
        }
        decode_hex(text.trim(), label)
    }
}

/// Validates and parses an explicit `--mongrel-kv-expected-base-fingerprint <hex|path>` argument.
pub fn parse_base_fingerprint_arg(raw: &str) -> Result<(String, Option<bool>), MongrelError> {
    let trimmed = raw.trim();
    let path_like = trimmed.ends_with(".json")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || Path::new(trimmed).exists();
    if path_like {
        let p = Path::new(trimmed);
        if let Ok(lm) = fs::symlink_metadata(p) {
            if lm.file_type().is_symlink() {
                return Err(MongrelError::Security(format!(
                    "refusing symlinked base fingerprint file '{trimmed}'"
                )));
            }
        }
        let fp = read_base_fingerprint_file(p)?;
        let vo = fp.vo_basis_sha256.ok_or_else(|| {
            MongrelError::Security("base fingerprint file missing vo_basis_sha256".into())
        })?;
        return Ok((vo, fp.is_oscar_rv_folded));
    }
    parse_hex_32(trimmed, "expected_base_fingerprint")?;
    Ok((trimmed.to_ascii_lowercase(), None))
}

fn merge_policy(
    base: &PageSecurityPolicy,
    req: &MongrelRequest,
) -> Result<PageSecurityPolicy, MongrelError> {
    let mut p = base.clone();
    if let Some(crc) = req.expected_crc32 {
        if p.expected_crc32.is_some_and(|cfg| cfg != crc) {
            return Err(MongrelError::Security(
                "request expected_crc32 conflicts with configured policy".into(),
            ));
        }
        p.expected_crc32 = Some(crc);
    }
    if let Some(ref sha) = req.expected_sha256 {
        parse_hex_32(sha, "request expected_sha256")?;
        if p.expected_sha256
            .as_ref()
            .is_some_and(|cfg| !eq_hex_ct(cfg, sha))
        {
            return Err(MongrelError::Security(
                "request expected_sha256 conflicts with configured policy".into(),
            ));
        }
        p.expected_sha256 = Some(sha.trim().to_ascii_lowercase());
    }
    if req.base_fingerprint.is_some() {
        p.require_manifest = true;
        p.require_base_fingerprint = true;
    }
    if req.system_prompt_sha256.is_some() {
        p.require_manifest = true;
        p.require_system_prompt_sha256 = true;
    }
    Ok(p)
}

/// Loads and cryptographically verifies a confined MongrelKV page bundle from disk using
/// descriptor-pinned `O_NOFOLLOW` confinement (`SECURITY.md` §4) and a TOCTOU-safe
/// stat-verified path-metadata fast path (`(dev, ino, size, mtime, ctime)`).
///
/// Under the default (`strict_disk_reverify == false`), opens the confined file descriptors,
/// verifies `S_ISREG` and bounded size via `fstat(fd)`, and checks the lightweight path-metadata
/// and verified-page digest caches BEFORE reading any page bytes from disk, re-verifying bundle
/// identity immediately before returning on a warm hit. On any stat mismatch, miss, or
/// `strict_disk_reverify == true`, evicts stale metadata fail-closed and reads atomically via
/// single-`parent_fd` `read_confined_page_bundle` with pre/post stat stability checks while
/// preserving `#![forbid(unsafe_code)]`.
pub fn load_page(
    req: &MongrelRequest,
    cfg: &MongrelConfig,
) -> Result<VerifiedMongrelPage, MongrelError> {
    if !cfg.enabled() {
        return Err(MongrelError::Disabled);
    }
    if req.page_path.as_os_str().is_empty() {
        return Err(MongrelError::Validation(
            "page_path must not be empty".into(),
        ));
    }
    let max_blob = resolve_max_mkkv_blob_bytes()?;
    let policy = merge_policy(&cfg.policy, req)?;
    let policy_static_digest = compute_policy_static_digest(cfg)?;
    let strict_disk_reverify = cfg.effective_strict_disk_reverify();

    let (pre_stat, pm_key) = if !strict_disk_reverify {
        let statted = open_and_stat_confined_bundle(&req.page_path, &cfg.allowed_dirs, max_blob)?;
        let key = PathMetaKey {
            allowed_dirs_digest: compute_allowed_dirs_digest(&cfg.allowed_dirs),
            tenant_id: req.tenant_id.clone().unwrap_or_default(),
            page_path: req.page_path.to_string_lossy().into_owned(),
            policy_static_digest: policy_static_digest.clone(),
        };
        match cfg.caches.inner.get_path_meta(&key) {
            Some(meta) if meta.bundle_id == statted.bundle_id => {
                let validated = validate_cached_meta_for_request(
                    cfg,
                    req,
                    &policy,
                    meta.format,
                    &meta.page_sha256,
                    meta.page_crc32,
                    meta.manifest.as_ref(),
                    meta.raw_sidecar_verified,
                )?;
                if let Some(cached) = cfg.caches.inner.get_digest_hit_only(&meta.digest_key) {
                    if !verify_statted_bundle_unchanged(&statted, max_blob)? {
                        cfg.caches.inner.evict_stale_path_meta(&key);
                        return Err(MongrelError::Security(format!(
                            "confined bundle for '{}' changed before cache return (TOCTOU)",
                            statted.page_leaf
                        )));
                    }
                    cfg.caches.inner.record_stat_path_hit();
                    return Ok(materialize_verified_page_from_digest(&cached, validated));
                }
                // Decoded payload was evicted from the digest cache -> fall back to disk read.
                cfg.caches.inner.record_stat_path_miss();
                cfg.caches.inner.remove_path_meta(&key);
            }
            Some(_) => {
                // File stat identity changed (including same-size overwrite + mtime restore where
                // ctime advances) -> evict stale metadata fail-closed and re-read atomically.
                cfg.caches.inner.evict_stale_path_meta(&key);
            }
            None => {
                cfg.caches.inner.record_stat_path_miss();
            }
        }
        (Some(statted), Some(key))
    } else {
        (None, None)
    };

    let (verified, _crc32) = load_page_from_confined_disk(
        pre_stat,
        max_blob,
        req,
        cfg,
        &policy,
        policy_static_digest,
        pm_key,
    )?;
    Ok(verified)
}

fn load_page_from_confined_disk(
    pre_stat: Option<StattedConfinedBundle>,
    max_blob: usize,
    req: &MongrelRequest,
    cfg: &MongrelConfig,
    policy: &PageSecurityPolicy,
    policy_static_digest: String,
    pm_key: Option<PathMetaKey>,
) -> Result<(VerifiedMongrelPage, u32), MongrelError> {
    let read_bundle =
        read_confined_bundle_atomic(&req.page_path, &cfg.allowed_dirs, max_blob, pre_stat)?;
    cfg.caches.inner.record_disk_read();

    let page_crc32 = crc32_ieee(&read_bundle.page_bytes);
    let page_sha256 = sha256_hex(&read_bundle.page_bytes);
    let manifest_sha256 = read_bundle.manifest_bytes.as_deref().map(sha256_hex);
    let raw_sha256 = read_bundle.raw_bytes.as_deref().map(sha256_hex);
    let digest_key = VerificationDigestKey {
        page_sha256: page_sha256.clone(),
        page_crc32,
        manifest_sha256,
        raw_sha256,
        policy_static_digest,
    };

    if let Some(cached) = cfg.caches.inner.get_by_digest(&digest_key) {
        let validated = validate_cached_meta_for_request(
            cfg,
            req,
            policy,
            cached.format,
            &cached.page_sha256,
            cached.page_crc32,
            cached.manifest.as_ref(),
            cached.raw_sidecar_verified,
        )?;
        let verified = materialize_verified_page_from_digest(&cached, validated);
        if let (Some(key), Some(bundle_id), Some(rel_page_path), Some(resolved_path)) = (
            pm_key,
            read_bundle.stable_bundle_id,
            read_bundle.rel_page_path,
            read_bundle.resolved_path,
        ) {
            cfg.caches.inner.insert_path_meta(
                key,
                PathMetaCacheEntry {
                    bundle_id,
                    rel_page_path,
                    resolved_path,
                    canonical_path: read_bundle.canonical_path,
                    digest_key,
                    format: cached.format,
                    page_sha256: cached.page_sha256,
                    page_crc32: cached.page_crc32,
                    n_tokens: cached.n_tokens,
                    manifest: cached.manifest,
                    raw_sidecar_verified: cached.raw_sidecar_verified,
                },
            );
        }
        return Ok((verified, page_crc32));
    }

    let manifest = read_bundle
        .manifest_bytes
        .as_deref()
        .map(parse_manifest_json)
        .transpose()?;
    let raw_sidecar_verified = read_bundle.raw_bytes.is_some();
    let verified = verify_bytes(
        &read_bundle.page_bytes,
        manifest,
        read_bundle.raw_bytes.as_deref(),
        req,
        cfg,
        policy,
    )?;

    let digest_entry = VerifiedDigestCacheEntry {
        format: verified.format,
        page_sha256: verified.page_sha256.clone(),
        page_crc32,
        n_tokens: verified.n_tokens,
        manifest: verified.manifest.clone(),
        raw_sidecar_verified,
        payload: Arc::new(verified.payload.clone()),
    };
    let cache_bytes =
        estimate_digest_entry_bytes(&digest_key, &digest_entry).max(read_bundle.page_bytes.len());
    cfg.caches
        .inner
        .insert_digest(digest_key.clone(), digest_entry, cache_bytes);
    if let (Some(key), Some(bundle_id), Some(rel_page_path), Some(resolved_path)) = (
        pm_key,
        read_bundle.stable_bundle_id,
        read_bundle.rel_page_path,
        read_bundle.resolved_path,
    ) {
        cfg.caches.inner.insert_path_meta(
            key,
            PathMetaCacheEntry {
                bundle_id,
                rel_page_path,
                resolved_path,
                canonical_path: read_bundle.canonical_path,
                digest_key,
                format: verified.format,
                page_sha256: verified.page_sha256.clone(),
                page_crc32,
                n_tokens: verified.n_tokens,
                manifest: verified.manifest.clone(),
                raw_sidecar_verified,
            },
        );
    }

    Ok((verified, page_crc32))
}

/// Verifies an in-memory MongrelKV page against `policy` and derives its normative isolation salt.
pub fn verify_bytes(
    blob: &[u8],
    manifest: Option<MemoryPageManifest>,
    raw_sidecar: Option<&[u8]>,
    req: &MongrelRequest,
    cfg: &MongrelConfig,
    policy: &PageSecurityPolicy,
) -> Result<VerifiedMongrelPage, MongrelError> {
    let mut effective_policy = policy.clone();
    if manifest.is_some() && effective_policy.current_unix_ts.is_none() {
        let now_u64 = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| MongrelError::Security(format!("system clock precedes UNIX_EPOCH: {e}")))?
            .as_secs();
        let now_i64 = i64::try_from(now_u64)
            .map_err(|_| MongrelError::Security("system clock timestamp overflows i64".into()))?;
        effective_policy.current_unix_ts = Some(now_i64);
    }
    let policy = &effective_policy;

    let format = PageFormat::detect(blob)?;
    let page_sha256 = sha256_hex(blob);
    let prov = resolve_request_provenance(req, policy, manifest.as_ref())?;
    let bound_sys = prov.bound_sys;
    let captured_origin = prov.captured_origin;
    let eff_sys = prov.eff_sys.as_deref();
    let eff_bfp = prov.eff_bfp.as_deref();

    let rope_base = req.rope_base.or(cfg.rope_base);
    let rope_dim = req.rope_dim.or(cfg.rope_dim);
    let rope_style = req.rope_style.or(cfg.rope_style);
    let tenant = req.tenant_id.as_deref().unwrap_or("");

    match format {
        PageFormat::Mkkv => {
            let page = decode_mkkv_with_options(blob, false)?;
            verify_page_security(
                blob,
                policy,
                manifest.as_ref(),
                raw_sidecar,
                Some(&page),
                None,
                bound_sys.as_deref(),
                req.base_fingerprint.as_deref(),
            )?;
            if page.n_tokens == 0 {
                return Err(MongrelError::Validation("MKKV n_tokens == 0".into()));
            }
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                tenant,
                &[page_sha256.as_str()],
                eff_sys,
                eff_bfp,
                req.pos_offset,
            )?;
            Ok(VerifiedMongrelPage {
                format,
                page_sha256,
                isolation_salt,
                pos_offset: req.pos_offset,
                captured_origin,
                n_tokens: page.n_tokens,
                rope_base,
                rope_dim,
                rope_style,
                manifest,
                payload: MongrelPayload::Mkkv(page),
            })
        }
        PageFormat::Mhsp => {
            let page = Qwen4StatePage::decode(blob)?;
            verify_page_security(
                blob,
                policy,
                manifest.as_ref(),
                raw_sidecar,
                None,
                Some(&page.envelope),
                bound_sys.as_deref(),
                req.base_fingerprint.as_deref(),
            )?;
            if req.pos_offset != 0 || captured_origin != 0 {
                return Err(MongrelError::Security(
                    "MHSP requires pos_offset == 0 and captured_token_origin == 0".into(),
                ));
            }
            if page.envelope.n_pos == 0 {
                return Err(MongrelError::Validation("MHSP n_pos == 0".into()));
            }
            page.recurrent_quant()?;
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                tenant,
                &[page_sha256.as_str()],
                eff_sys,
                eff_bfp,
                0,
            )?;
            Ok(VerifiedMongrelPage {
                format,
                page_sha256,
                isolation_salt,
                pos_offset: 0,
                captured_origin: 0,
                n_tokens: page.envelope.n_pos,
                rope_base,
                rope_dim,
                rope_style,
                manifest,
                payload: MongrelPayload::Mhsp(page),
            })
        }
        PageFormat::Chsp => {
            let page = CascadeStatePage::decode(blob)?;
            verify_page_security(
                blob,
                policy,
                manifest.as_ref(),
                raw_sidecar,
                None,
                Some(&page.envelope),
                bound_sys.as_deref(),
                req.base_fingerprint.as_deref(),
            )?;
            if req.pos_offset != 0 || captured_origin != 0 {
                return Err(MongrelError::Security(
                    "CHSP requires pos_offset == 0 and captured_token_origin == 0".into(),
                ));
            }
            if page.envelope.n_pos == 0 {
                return Err(MongrelError::Validation("CHSP n_pos == 0".into()));
            }
            page.recurrent_quant()?;
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                tenant,
                &[page_sha256.as_str()],
                eff_sys,
                eff_bfp,
                0,
            )?;
            Ok(VerifiedMongrelPage {
                format,
                page_sha256,
                isolation_salt,
                pos_offset: 0,
                captured_origin: 0,
                n_tokens: page.envelope.n_pos,
                rope_base,
                rope_dim,
                rope_style,
                manifest,
                payload: MongrelPayload::Chsp(page),
            })
        }
    }
}

fn check_finite(vals: &[f32], label: &str) -> Result<(), MongrelError> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(MongrelError::Validation(format!(
            "{label} contains non-finite value"
        )));
    }
    Ok(())
}

/// Lock-free pre-flight compatibility check against `weights` (zero cache mutation).
pub fn check_page_compatibility(
    weights: &TransformerWeights,
    page: &VerifiedMongrelPage,
) -> Result<(), MongrelError> {
    let profile = &weights.profile;
    if let Some(base) = page.rope_base {
        if !base.is_finite() || base <= 1.0 {
            return Err(MongrelError::Validation(format!(
                "invalid rope_base {base} (must be finite and > 1.0)"
            )));
        }
    }
    if let Some(dim) = page.rope_dim {
        if dim == 0 || !dim.is_multiple_of(2) || (dim as usize) > profile.head_dim {
            return Err(MongrelError::Validation(format!(
                "invalid rope_dim {dim} for head_dim {}",
                profile.head_dim
            )));
        }
    }
    if let Some(style) = page.rope_style {
        if style != RopeStyle::NeoX {
            return Err(MongrelError::Validation(format!(
                "unsupported rope_style {:?}: Lux rotary kernels use RopeStyle::NeoX",
                style
            )));
        }
    }

    let end = page.end_pos()?;
    if end == 0 || end > profile.max_position_embeddings {
        return Err(MongrelError::Geometry(format!(
            "page end {end} exceeds max_position_embeddings {}",
            profile.max_position_embeddings
        )));
    }

    if profile.is_looped()
        || profile.is_moe()
        || profile.sparse_index_topk.is_some()
        || profile.hc_mult > 1
        || matches!(
            profile.arch,
            ArchKind::Inkling2LoopMoE | ArchKind::Qwen38FlashNext | ArchKind::DeepSeekMLA
        )
        || profile
            .layer_types
            .iter()
            .any(|k| matches!(k, LayerKind::MlaSparse | LayerKind::QsaSparse))
    {
        return Err(MongrelError::UnsupportedArchitecture(format!(
            "model '{}' ({:?}) uses looped/MoE/MLA/QSA ops unsupported by Lux MongrelKV",
            profile.name, profile.arch
        )));
    }

    match &page.payload {
        MongrelPayload::Mkkv(mkkv) => check_mkkv_compat(weights, page, mkkv),
        MongrelPayload::Mhsp(mhsp) => check_mhsp_compat(weights, mhsp),
        MongrelPayload::Chsp(_) => Err(MongrelError::UnsupportedArchitecture(
            "CHSP Mamba-2 hybrid state pages are not supported by Lux (no Mamba-2 SSM layers)"
                .into(),
        )),
    }
}

fn check_mkkv_compat(
    weights: &TransformerWeights,
    page: &VerifiedMongrelPage,
    mkkv: &MkkvPage,
) -> Result<(), MongrelError> {
    if mkkv.scope.is_k_only_mla() {
        return Err(MongrelError::UnsupportedArchitecture(
            "MKKV generic_mla (scope_id=9) K-only MLA pages are not supported by Lux attention caches"
                .into(),
        ));
    }
    let profile = &weights.profile;
    if profile.arch != ArchKind::Qwen25Dense
        || profile.layer_types.len() != weights.layers.len()
        || weights
            .layers
            .iter()
            .any(|l| !matches!(l.attn, LayerAttnWeights::Full(_)))
    {
        return Err(MongrelError::UnsupportedArchitecture(
            "MKKV requires an attention-only model (Qwen25Dense / sparse global+SWA)".into(),
        ));
    }

    let has_swa = profile.layer_types.contains(&LayerKind::SlidingAttention);
    if has_swa {
        let end = page.end_pos()?;
        if profile.sliding_window == 0 || end > profile.sliding_window {
            return Err(MongrelError::Geometry(format!(
                "sparse MKKV end {end} exceeds SWA sliding_window {}",
                profile.sliding_window
            )));
        }
    }

    let delta_pos = i128::from(page.pos_offset) - i128::from(page.captured_origin);
    if delta_pos != 0 {
        if profile.yarn_factor.is_some_and(|f| f > 1.0) {
            return Err(MongrelError::Validation(
                "MKKV scalar RoPE rebasing is forbidden on YaRN-scaled models".into(),
            ));
        }
        let base = page.rope_base.unwrap_or(profile.rope_theta);
        if !base.is_finite() || base <= 1.0 {
            return Err(MongrelError::Validation(format!(
                "invalid RoPE base {base} for rebasing"
            )));
        }
        let rdim = page.rope_dim.map_or(profile.rotary_dim, |d| d as usize);
        if rdim > profile.head_dim || !rdim.is_multiple_of(2) {
            return Err(MongrelError::Validation(format!(
                "invalid RoPE dim {rdim} for head_dim {}",
                profile.head_dim
            )));
        }
    }

    let expected_globals: BTreeSet<usize> = profile
        .layer_types
        .iter()
        .enumerate()
        .filter_map(|(lid, &k)| (k == LayerKind::FullAttention).then_some(lid))
        .collect();
    let expected_swa: BTreeSet<usize> = profile
        .layer_types
        .iter()
        .enumerate()
        .filter_map(|(lid, &k)| (k == LayerKind::SlidingAttention).then_some(lid))
        .collect();
    let mut seen_globals = BTreeSet::new();
    let mut seen_swa = BTreeSet::new();
    for pl in &mkkv.layers {
        let lid = usize::from(pl.layer_id);
        if lid >= weights.layers.len() {
            return Err(MongrelError::Geometry(format!(
                "MKKV layer {lid} out of range (model has {} layers)",
                weights.layers.len()
            )));
        }
        if pl.is_global {
            if !expected_globals.contains(&lid) {
                return Err(MongrelError::Geometry(format!(
                    "MKKV global layer {lid} targets non-global model layer {:?}",
                    profile.layer_types[lid]
                )));
            }
            if !seen_globals.insert(lid) {
                return Err(MongrelError::Geometry(format!(
                    "MKKV duplicate layer {lid}"
                )));
            }
        } else {
            if !expected_swa.contains(&lid) {
                return Err(MongrelError::UnsupportedArchitecture(format!(
                    "MKKV local-SWA layer {lid} disagrees with model layer kind {:?}",
                    profile.layer_types[lid]
                )));
            }
            if delta_pos != 0 {
                return Err(MongrelError::UnsupportedArchitecture(format!(
                    "MKKV local-SWA layer {lid} cannot be RoPE-rebased with non-zero delta_pos={delta_pos}"
                )));
            }
            if !seen_swa.insert(lid) {
                return Err(MongrelError::Geometry(format!(
                    "MKKV duplicate layer {lid}"
                )));
            }
        }
        let eff_quant = pl.effective_quant(mkkv.quant);
        match eff_quant {
            KvQuantKind::Bf16
            | KvQuantKind::Int8Group32
            | KvQuantKind::Int4Group32
            | KvQuantKind::KInt8VInt4Group32Fwht
            | KvQuantKind::KInt4VInt4Group32Fwht => {
                let (exp_k_d, exp_v_d, exp_k_s, exp_v_s) = expected_layer_kv_lengths(
                    mkkv.scope,
                    eff_quant,
                    mkkv.n_tokens,
                    mkkv.n_kv_heads,
                    pl.head_dim,
                )?;
                if pl.k_data.len() != exp_k_d
                    || pl.v_data.len() != exp_v_d
                    || pl.k_scales_f16.len() != exp_k_s
                    || pl.v_scales_f16.len() != exp_v_s
                {
                    return Err(MongrelError::Validation(format!(
                        "MKKV layer {lid} wire lengths mismatch expected ({exp_k_d}/{exp_k_s}, {exp_v_d}/{exp_v_s}) for quant '{}'",
                        eff_quant.as_str()
                    )));
                }
            }
            KvQuantKind::MlaInt4Group32Fwht | KvQuantKind::MlaInt4Group32FwhtB512 => {
                return Err(MongrelError::UnsupportedArchitecture(format!(
                    "MKKV layer {lid} uses MLA quant '{}' unsupported by Lux attention caches",
                    eff_quant.as_str()
                )));
            }
        }
        if usize::from(mkkv.n_kv_heads) != profile.num_key_value_heads {
            return Err(MongrelError::Geometry(format!(
                "MKKV n_kv_heads {} != model {}",
                mkkv.n_kv_heads, profile.num_key_value_heads
            )));
        }
        if usize::from(pl.head_dim) != profile.head_dim {
            return Err(MongrelError::Geometry(format!(
                "MKKV layer {lid} head_dim {} != model {}",
                pl.head_dim, profile.head_dim
            )));
        }
    }

    if seen_globals != expected_globals {
        return Err(MongrelError::Geometry(format!(
            "MKKV covers {} of {} global full-attention layers (all global layers must be covered)",
            seen_globals.len(),
            expected_globals.len()
        )));
    }
    if !seen_swa.is_empty()
        && seen_swa.len() != expected_swa.len()
        && mkkv.scope != MongrelKvScope::FaPlus22
    {
        return Err(MongrelError::UnsupportedArchitecture(format!(
            "MKKV covers {} of {} SWA layers (must be 0%, 100%, or fa_plus_22)",
            seen_swa.len(),
            expected_swa.len()
        )));
    }
    Ok(())
}

fn check_mhsp_compat(
    weights: &TransformerWeights,
    mhsp: &Qwen4StatePage,
) -> Result<(), MongrelError> {
    let profile = &weights.profile;
    if profile.arch != ArchKind::Qwen35Hybrid
        || profile.layer_types.contains(&LayerKind::SlidingAttention)
    {
        return Err(MongrelError::UnsupportedArchitecture(format!(
            "MHSP requires Qwen35Hybrid model without SWA layers, got {:?}",
            profile.arch
        )));
    }
    if mhsp.header.has_mtp != 0
        || mhsp
            .layers
            .iter()
            .any(|l| l.row.layer_type == MHSP_LAYER_TYPE_MTP)
    {
        return Err(MongrelError::UnsupportedArchitecture(
            "MHSP carries MTP next-n state unsupported in Lux hydration".into(),
        ));
    }
    if mhsp.header.hc != 1 {
        return Err(MongrelError::UnsupportedArchitecture(format!(
            "MHSP hyper-connections hc={} unsupported in Lux (requires hc=1)",
            mhsp.header.hc
        )));
    }
    if !mhsp.ple_conv.is_empty() {
        return Err(MongrelError::UnsupportedArchitecture(
            "MHSP carries stateful PLE conv unsupported in Lux hydration".into(),
        ));
    }
    if mhsp.header.enable_thinking != 0 {
        return Err(MongrelError::Validation(
            "MHSP enable_thinking != 0 is unsupported in Lux hydration".into(),
        ));
    }
    if mhsp.header.idx_hd != 0
        || mhsp.header.idx_kpool != 0
        || mhsp.layers.iter().any(|l| l.indexer.is_some())
    {
        return Err(MongrelError::UnsupportedArchitecture(
            "MHSP QSA sparse indexer hydration is not supported in Lux".into(),
        ));
    }
    if mhsp.header.hidden as usize != profile.hidden_size {
        return Err(MongrelError::Geometry(format!(
            "MHSP hidden {} != model {}",
            mhsp.header.hidden, profile.hidden_size
        )));
    }
    if mhsp.header.vocab as usize != profile.vocab_size {
        return Err(MongrelError::Geometry(format!(
            "MHSP vocab {} != model {}",
            mhsp.header.vocab, profile.vocab_size
        )));
    }
    for &tok in &mhsp.tok_hist {
        if tok < 0 || (tok as usize) >= profile.vocab_size {
            return Err(MongrelError::Geometry(format!(
                "MHSP tok_hist entry {tok} out of vocab range [0, {})",
                profile.vocab_size
            )));
        }
    }

    let mut covered_gdn = BTreeSet::new();
    let mut covered_full = BTreeSet::new();
    for layer in &mhsp.layers {
        let lid = usize::from(layer.row.layer_id);
        let Some(blk) = weights.layers.get(lid) else {
            return Err(MongrelError::Geometry(format!(
                "MHSP layer {lid} out of range (model has {} layers)",
                weights.layers.len()
            )));
        };
        match (layer.row.layer_type, &blk.attn) {
            (MHSP_LAYER_TYPE_GDN, LayerAttnWeights::DeltaNet(dn)) => {
                if !covered_gdn.insert(lid) {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP duplicate GDN layer {lid}"
                    )));
                }
                let Some(gdn) = &layer.gdn else {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP GDN layer {lid} missing gdn payload"
                    )));
                };
                if gdn.conv_state.is_none() || gdn.state.is_none() {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP GDN layer {lid} missing conv_state or state"
                    )));
                }
                if dn.conv_weight.is_none() {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP GDN layer {lid} has conv_state but model layer has no conv_weight"
                    )));
                }
                if mhsp.header.gdn_nk as usize != dn.num_k_heads
                    || mhsp.header.gdn_nv as usize != dn.num_v_heads
                    || mhsp.header.gdn_dk as usize != dn.k_head_dim
                    || mhsp.header.gdn_dv as usize != dn.v_head_dim
                    || mhsp.header.gdn_dconv as usize != dn.conv_kernel_size
                {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP GDN layer {lid} geometry mismatch"
                    )));
                }
            }
            (MHSP_LAYER_TYPE_QSA, LayerAttnWeights::Full(_)) => {
                if !covered_full.insert(lid) {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP duplicate full-attention layer {lid}"
                    )));
                }
                if layer.k_bytes.is_none() || layer.v_bytes.is_none() {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP full-attention layer {lid} missing KV bytes"
                    )));
                }
                if mhsp.header.n_kv_heads as usize != profile.num_key_value_heads
                    || mhsp.header.head_dim as usize != profile.head_dim
                {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP full-attention layer {lid} KV geometry mismatch"
                    )));
                }
            }
            _ => {
                return Err(MongrelError::Geometry(format!(
                    "MHSP layer {lid} type {} mismatches model layer kind",
                    layer.row.layer_type
                )));
            }
        }
    }

    let expected_gdn = weights
        .layers
        .iter()
        .filter(|l| matches!(l.attn, LayerAttnWeights::DeltaNet(_)))
        .count();
    let expected_full = weights
        .layers
        .iter()
        .filter(|l| matches!(l.attn, LayerAttnWeights::Full(_)))
        .count();
    if covered_gdn.len() != expected_gdn
        || covered_full.len() != expected_full
        || covered_gdn.len() != mhsp.header.n_gdn as usize
        || covered_full.len() != mhsp.header.n_qsa as usize
    {
        return Err(MongrelError::Geometry(format!(
            "MHSP covers ({} GDN, {} Full) != model/header ({expected_gdn}/{} GDN, {expected_full}/{} Full)",
            covered_gdn.len(),
            covered_full.len(),
            mhsp.header.n_gdn,
            mhsp.header.n_qsa,
        )));
    }
    Ok(())
}

/// Transposes token-major `[L, H_kv, D]` KV tensors into Lux head-major `[H_kv, L, D]`.
fn transpose_lhd_to_hld(src: &[f32], seq_len: usize, h_kv: usize, head_dim: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; h_kv * seq_len * head_dim];
    for t in 0..seq_len {
        for h in 0..h_kv {
            let s = (t * h_kv + h) * head_dim;
            let d = (h * seq_len + t) * head_dim;
            dst[d..d + head_dim].copy_from_slice(&src[s..s + head_dim]);
        }
    }
    dst
}

/// Converts post-RoPE `[H_kv, L, D]` f32 keys at `positions[L]` back to pre-RoPE `[H_kv, L, D]` f64
/// for `RaggedKVCache::append_kv` using exact `f64` inverse rotation `R(-pos)`.
fn inverse_rope_hld_to_f64(
    k_rot_hld: &[f32],
    positions: &[u64],
    h_kv: usize,
    cache: &ModelCache,
) -> Result<Vec<f64>, MongrelError> {
    let seq_len = positions.len();
    let d = cache.spec.head_dim;
    let mut out = vec![0.0f64; h_kv * seq_len * d];
    let mut tmp = vec![0.0f64; d];
    for h in 0..h_kv {
        for (t, &pos) in positions.iter().enumerate() {
            let off = (h * seq_len + t) * d;
            for j in 0..d {
                tmp[j] = f64::from(k_rot_hld[off + j]);
            }
            let pre = apply_rope_partial(&tmp, -(pos as f64), &cache.spec, Some(&cache.omega))
                .map_err(|e| MongrelError::Runtime(format!("inverse RoPE failed: {e}")))?;
            out[off..off + d].copy_from_slice(&pre);
        }
    }
    Ok(out)
}

/// Transposes MHSP canonical GDN state `[NV, DV, DK]` to Lux `[NV, DK, DV]`.
pub fn transpose_gdn_wire_to_lux(
    wire: &[f32],
    nv: usize,
    dv: usize,
    dk: usize,
) -> Result<Vec<f32>, MongrelError> {
    let expect = nv * dv * dk;
    if wire.len() != expect {
        return Err(MongrelError::Geometry(format!(
            "MHSP GDN state len {} != {expect}",
            wire.len()
        )));
    }
    check_finite(wire, "MHSP GDN state")?;
    let mut out = vec![0.0f32; expect];
    for h in 0..nv {
        let base = h * dv * dk;
        for iv in 0..dv {
            for ik in 0..dk {
                out[base + ik * dv + iv] = wire[base + iv * dk + ik];
            }
        }
    }
    Ok(out)
}

/// Converts MHSP tap-major `conv_state` `[dconv - 1, conv_dim]` (oldest..newest) to Lux
/// channel-major `[conv_dim, conv_kernel_size]` with expired slot `st[c, 0] = 0.0` and active
/// history in `st[c, 1..conv_kernel_size]`.
pub fn convert_conv_wire_to_lux(
    wire: &[f32],
    conv_dim: usize,
    conv_kernel_size: usize,
) -> Result<Vec<f32>, MongrelError> {
    if conv_kernel_size == 0 {
        return Err(MongrelError::Geometry(
            "DeltaNet conv_kernel_size must be >= 1".into(),
        ));
    }
    let hist = conv_kernel_size - 1;
    let expect = hist * conv_dim;
    if wire.len() != expect {
        return Err(MongrelError::Geometry(format!(
            "MHSP conv_state len {} != {expect}",
            wire.len()
        )));
    }
    check_finite(wire, "MHSP conv_state")?;
    let mut out = vec![0.0f32; conv_dim * conv_kernel_size];
    for tap in 0..hist {
        for c in 0..conv_dim {
            out[c * conv_kernel_size + (1 + tap)] = wire[tap * conv_dim + c];
        }
    }
    Ok(out)
}

fn stage_hydration_tensors(
    weights: &TransformerWeights,
    cache: &ModelCache,
    page: &VerifiedMongrelPage,
) -> Result<CachedHydratedPage, ModelError> {
    check_page_compatibility(weights, page)?;
    let pos0 = page.pos_offset as usize;
    let n_tokens = page.n_tokens as usize;
    let end = page.end_pos()?;

    let profile = &weights.profile;
    let h_kv = profile.num_key_value_heads;
    let d = profile.head_dim;
    let positions: Vec<u64> = (pos0 as u64..end as u64).collect();

    let mut staged_kv: Vec<(usize, CachedStagedKv)> = Vec::new();
    let mut staged_dn: Vec<CachedStagedDeltaNet> = Vec::new();
    let mut attn_layers = Vec::new();
    let mut skipped_swa_layers = Vec::new();
    let mut deltanet_layers = Vec::new();

    match &page.payload {
        MongrelPayload::Mkkv(mkkv) => {
            let delta_pos = i128::from(page.pos_offset) - i128::from(page.captured_origin);
            let rebase_tbl = if delta_pos != 0 {
                let rdim = page.rope_dim.map_or(profile.rotary_dim, |x| x as usize);
                if rdim > 0 {
                    let base = page.rope_base.unwrap_or(profile.rope_theta);
                    let style = page.rope_style.unwrap_or(RopeStyle::NeoX);
                    Some(
                        PartialRopeDeltaTable::new_with_options(
                            delta_pos, d, rdim, base, style, 1.0, None,
                        )
                        .map_err(MongrelError::from)?,
                    )
                } else {
                    None
                }
            } else {
                None
            };

            let by_id: BTreeMap<usize, &MkkvLayer> = mkkv
                .layers
                .iter()
                .map(|l| (usize::from(l.layer_id), l))
                .collect();

            for (&lid, layer_cache) in &cache.full_attn {
                let Some(&pl) = by_id.get(&lid) else {
                    // Sparse global-only MKKV leaves SWA layers strictly untouched (zero phantom slots).
                    skipped_swa_layers.push(lid);
                    continue;
                };
                let (mut k_lhd, v_lhd) = dequantize_mkkv_layer_with_scope_to_f32(
                    pl,
                    mkkv.scope,
                    mkkv.quant,
                    mkkv.n_tokens,
                    mkkv.n_kv_heads,
                )
                .map_err(MongrelError::from)?;
                check_finite(&k_lhd, "MKKV K")?;
                check_finite(&v_lhd, "MKKV V")?;
                if let Some(ref tbl) = rebase_tbl {
                    for head in k_lhd.chunks_exact_mut(d) {
                        tbl.apply_in_place(head).map_err(MongrelError::from)?;
                    }
                    check_finite(&k_lhd, "MKKV rebased K")?;
                }
                let k_hld = transpose_lhd_to_hld(&k_lhd, n_tokens, h_kv, d);
                let v_hld = transpose_lhd_to_hld(&v_lhd, n_tokens, h_kv, d);
                let staged = match layer_cache {
                    FullAttnLayerCache::PhotonSemigroup(_) => CachedStagedKv::Photon {
                        k_rot: k_hld,
                        v: v_hld,
                    },
                    FullAttnLayerCache::Ragged(_) => CachedStagedKv::Ragged {
                        k_pre: inverse_rope_hld_to_f64(&k_hld, &positions, h_kv, cache)?,
                        v_f64: v_hld.into_iter().map(f64::from).collect(),
                    },
                };
                staged_kv.push((lid, staged));
                attn_layers.push(lid);
            }
        }
        MongrelPayload::Mhsp(mhsp) => {
            let is_q8 = mhsp.header.kv_type.is_q8_0();
            for layer in &mhsp.layers {
                let lid = usize::from(layer.row.layer_id);
                match layer.row.layer_type {
                    MHSP_LAYER_TYPE_GDN => {
                        let dn_state = cache.deltanet.get(&lid).ok_or_else(|| {
                            MongrelError::Geometry(format!(
                                "missing DeltaNet cache for layer {lid}"
                            ))
                        })?;
                        let gdn = layer.gdn.as_ref().expect("checked in check_mhsp_compat");
                        let conv_wire = gdn.conv_state.as_ref().expect("checked conv");
                        let st_wire = gdn.state.as_ref().expect("checked state");
                        let recurrent_state = transpose_gdn_wire_to_lux(
                            st_wire,
                            dn_state.dims.num_v_heads,
                            dn_state.dims.v_head_dim,
                            dn_state.dims.k_head_dim,
                        )?;
                        let conv_state = convert_conv_wire_to_lux(
                            conv_wire,
                            dn_state.conv_dim,
                            dn_state.conv_kernel_size,
                        )?;
                        staged_dn.push(CachedStagedDeltaNet {
                            layer_id: lid,
                            recurrent_state,
                            conv_state,
                        });
                        deltanet_layers.push(lid);
                    }
                    MHSP_LAYER_TYPE_QSA => {
                        let layer_cache = cache.full_attn.get(&lid).ok_or_else(|| {
                            MongrelError::Geometry(format!(
                                "missing FullAttn cache for layer {lid}"
                            ))
                        })?;
                        let k_raw = layer.k_bytes.as_ref().expect("checked k");
                        let v_raw = layer.v_bytes.as_ref().expect("checked v");
                        let k_lhd = dequantize_hybrid_kv_to_f32(
                            k_raw,
                            is_q8,
                            mhsp.envelope.n_pos,
                            mhsp.header.n_kv_heads,
                            mhsp.header.head_dim,
                            "MHSP QSA K",
                        )
                        .map_err(MongrelError::from)?;
                        let v_lhd = dequantize_hybrid_kv_to_f32(
                            v_raw,
                            is_q8,
                            mhsp.envelope.n_pos,
                            mhsp.header.n_kv_heads,
                            mhsp.header.head_dim,
                            "MHSP QSA V",
                        )
                        .map_err(MongrelError::from)?;
                        check_finite(&k_lhd, "MHSP QSA K")?;
                        check_finite(&v_lhd, "MHSP QSA V")?;
                        let k_hld = transpose_lhd_to_hld(&k_lhd, n_tokens, h_kv, d);
                        let v_hld = transpose_lhd_to_hld(&v_lhd, n_tokens, h_kv, d);
                        let staged = match layer_cache {
                            FullAttnLayerCache::PhotonSemigroup(_) => CachedStagedKv::Photon {
                                k_rot: k_hld,
                                v: v_hld,
                            },
                            FullAttnLayerCache::Ragged(_) => CachedStagedKv::Ragged {
                                k_pre: inverse_rope_hld_to_f64(&k_hld, &positions, h_kv, cache)?,
                                v_f64: v_hld.into_iter().map(f64::from).collect(),
                            },
                        };
                        staged_kv.push((lid, staged));
                        attn_layers.push(lid);
                    }
                    _ => unreachable!("checked in check_mhsp_compat"),
                }
            }
            attn_layers.sort_unstable();
            deltanet_layers.sort_unstable();
        }
        MongrelPayload::Chsp(_) => unreachable!("rejected in check_page_compatibility"),
    }

    Ok(CachedHydratedPage::new(
        page.format,
        page.n_tokens,
        page.pos_offset,
        staged_kv,
        staged_dn,
        attn_layers,
        skipped_swa_layers,
        deltanet_layers,
    ))
}

fn validate_cache_ready_for_hydration(cache: &ModelCache, pos0: usize) -> Result<(), ModelError> {
    if cache.is_mongrel_hydrated() {
        return Err(MongrelError::Validation("cache is already MongrelKV-hydrated".into()).into());
    }
    if cache.seq_len != pos0 {
        return Err(MongrelError::Validation(format!(
            "cache seq_len ({}) must equal page pos_offset ({pos0})",
            cache.seq_len
        ))
        .into());
    }
    for (&lid, layer_cache) in &cache.full_attn {
        let cur = match layer_cache {
            FullAttnLayerCache::PhotonSemigroup(ps) => ps.total_tokens(),
            FullAttnLayerCache::Ragged(rag) => rag.total_tokens(),
        };
        if cur != pos0 {
            return Err(MongrelError::Validation(format!(
                "layer {lid} KV length ({cur}) disagrees with pos_offset ({pos0})"
            ))
            .into());
        }
    }
    Ok(())
}

fn commit_cached_hydrated_page(
    weights: &TransformerWeights,
    cache: &mut ModelCache,
    staged: &CachedHydratedPage,
    isolation_salt: &str,
) -> Result<HydrationReport, ModelError> {
    let pos0 = staged.pos_offset as usize;
    let n_tokens = staged.n_tokens as usize;
    let end = pos0
        .checked_add(n_tokens)
        .ok_or_else(|| MongrelError::Validation("pos_offset + n_tokens overflow".into()))?;
    if end == 0 || end > weights.profile.max_position_embeddings {
        return Err(MongrelError::Geometry(format!(
            "page end {end} exceeds max_position_embeddings {}",
            weights.profile.max_position_embeddings
        ))
        .into());
    }
    validate_cache_ready_for_hydration(cache, pos0)?;

    // Verify bidirectional exact layer coverage against the live `ModelCache` layer maps so
    // a cached entry can never silently leave an extra cache layer unhydrated.
    if staged.attn_layers.len() != staged.staged_kv.len() {
        return Err(MongrelError::Geometry(format!(
            "cached attn_layers ({}) disagrees with staged_kv ({})",
            staged.attn_layers.len(),
            staged.staged_kv.len()
        ))
        .into());
    }
    if staged.deltanet_layers.len() != staged.staged_dn.len() {
        return Err(MongrelError::Geometry(format!(
            "cached deltanet_layers ({}) disagrees with staged_dn ({})",
            staged.deltanet_layers.len(),
            staged.staged_dn.len()
        ))
        .into());
    }
    if staged.attn_layers.len() + staged.skipped_swa_layers.len() != cache.full_attn.len() {
        return Err(MongrelError::Geometry(format!(
            "cached hydration covers {} of {} full_attn cache layers",
            staged.attn_layers.len() + staged.skipped_swa_layers.len(),
            cache.full_attn.len()
        ))
        .into());
    }
    for &lid in cache.full_attn.keys() {
        let in_staged_kv = staged.staged_kv.iter().any(|(k, _)| *k == lid);
        let in_skipped = staged.skipped_swa_layers.contains(&lid);
        if in_staged_kv == in_skipped {
            return Err(MongrelError::Geometry(format!(
                "cached hydration does not uniquely account for live full_attn layer {lid}"
            ))
            .into());
        }
    }
    if staged.format == PageFormat::Mhsp {
        if staged.deltanet_layers.len() != cache.deltanet.len() {
            return Err(MongrelError::Geometry(format!(
                "cached MHSP hydration covers {} of {} deltanet cache layers",
                staged.deltanet_layers.len(),
                cache.deltanet.len()
            ))
            .into());
        }
        for &lid in cache.deltanet.keys() {
            if !staged.staged_dn.iter().any(|dn| dn.layer_id == lid) {
                return Err(MongrelError::Geometry(format!(
                    "cached MHSP hydration missing staged DeltaNet layer {lid}"
                ))
                .into());
            }
        }
    }

    for (lid, kv) in &staged.staged_kv {
        let Some(lc) = cache.full_attn.get(lid) else {
            return Err(
                MongrelError::Geometry(format!("missing FullAttn cache for layer {lid}")).into(),
            );
        };
        let variant_ok = matches!(
            (lc, kv),
            (
                FullAttnLayerCache::PhotonSemigroup(_),
                CachedStagedKv::Photon { .. }
            ) | (FullAttnLayerCache::Ragged(_), CachedStagedKv::Ragged { .. })
        );
        if !variant_ok {
            return Err(MongrelError::Validation(format!(
                "cached KV variant mismatch for layer {lid}"
            ))
            .into());
        }
    }
    for dn in &staged.staged_dn {
        let Some(slot) = cache.deltanet.get(&dn.layer_id) else {
            return Err(MongrelError::Geometry(format!(
                "missing DeltaNet cache for layer {}",
                dn.layer_id
            ))
            .into());
        };
        if slot.recurrent_state.len() != dn.recurrent_state.len()
            || slot.conv_state.len() != dn.conv_state.len()
        {
            return Err(MongrelError::Geometry(format!(
                "cached DeltaNet state length mismatch for layer {}",
                dn.layer_id
            ))
            .into());
        }
    }

    let positions: Vec<u64> = (pos0 as u64..end as u64).collect();
    let mut committed_kv: Vec<usize> = Vec::with_capacity(staged.staged_kv.len());
    for (lid, kv) in &staged.staged_kv {
        let layer_cache = cache
            .full_attn
            .get_mut(lid)
            .expect("validated full_attn layer");
        let res = match (layer_cache, kv) {
            (FullAttnLayerCache::PhotonSemigroup(ps), CachedStagedKv::Photon { k_rot, v }) => {
                ps.append(k_rot, v, &positions)
            }
            (FullAttnLayerCache::Ragged(rag), CachedStagedKv::Ragged { k_pre, v_f64 }) => rag
                .append_kv(k_pre, v_f64, &positions, 1, false)
                .map(|_| ())
                .map_err(ModelError::from),
            _ => unreachable!("staged variant verified above"),
        };
        if let Err(err) = res {
            for done_lid in committed_kv {
                if let Some(lc) = cache.full_attn.get_mut(&done_lid) {
                    let _ = match lc {
                        FullAttnLayerCache::PhotonSemigroup(ps) => {
                            if pos0 == 0 && ps.history_kv().is_none() {
                                ps.reset_empty()
                            } else {
                                ps.rollback_tokens(n_tokens)
                            }
                        }
                        FullAttnLayerCache::Ragged(rag) => {
                            rag.rollback_tokens(n_tokens).map_err(ModelError::from)
                        }
                    };
                }
            }
            return Err(err);
        }
        committed_kv.push(*lid);
    }

    for dn in &staged.staged_dn {
        let slot = cache
            .deltanet
            .get_mut(&dn.layer_id)
            .expect("validated deltanet layer");
        slot.reset();
        slot.recurrent_state.copy_from_slice(&dn.recurrent_state);
        slot.conv_state.copy_from_slice(&dn.conv_state);
    }

    cache.seq_len = end;
    cache.mongrel_prefix_len = end;
    cache.mongrel_isolation_salt = Some(isolation_salt.to_owned());

    Ok(HydrationReport {
        format: staged.format,
        n_tokens: staged.n_tokens,
        pos_offset: staged.pos_offset,
        attn_layers: staged.attn_layers.clone(),
        skipped_swa_layers: staged.skipped_swa_layers.clone(),
        deltanet_layers: staged.deltanet_layers.clone(),
        isolation_salt: isolation_salt.to_owned(),
    })
}

/// Two-phase atomic hydration of a verified MongrelKV page into `cache`.
///
/// Phase 1 validates compatibility, cache alignment, dequantizes, checks finiteness, applies FP64
/// RoPE rebasing (when `delta_pos != 0`), transposes layouts, and stages every layer buffer before
/// mutating `cache`. Phase 2 commits all staged tensors and updates `cache.seq_len` /
/// `cache.mongrel_isolation_salt` only on full success (rolling back on error).
pub fn hydrate_cache(
    weights: &TransformerWeights,
    cache: &mut ModelCache,
    page: &VerifiedMongrelPage,
) -> Result<HydrationReport, ModelError> {
    validate_cache_ready_for_hydration(cache, page.pos_offset as usize)?;
    let staged = stage_hydration_tensors(weights, cache, page)?;
    commit_cached_hydrated_page(weights, cache, &staged, &page.isolation_salt)
}

/// TOCTOU-safe stat-verified hydrated-first path loader and atomic hydrator.
///
/// Under the default (`strict_disk_reverify == false`), opens the confined file descriptors via
/// `openat(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`, verifies `S_ISREG` and bounded size via
/// `fstat(fd)`, checks `(dev, ino, size, mtime, ctime)` against `cfg`'s lightweight path-metadata
/// cache (zero raw blob retention), re-enforces every per-request security constraint in constant
/// time, checks `hydrated_cache` BEFORE reading any page bytes from disk or touching the
/// verified-page digest cache, and re-verifies the confined bundle identity immediately before
/// committing on a warm hit. On a hydrated hit, performs zero disk blob reads, zero SHA-256
/// re-hashing, zero wire decoding, and zero KV/DeltaNet dequantization, even if
/// `cfg.invalidate_digest_cache()` has evicted all host wire blobs. On any stat mismatch, miss,
/// or `strict_disk_reverify == true`, evicts stale metadata fail-closed and reads atomically via
/// single-`parent_fd` `read_confined_page_bundle` with pre/post stat stability verification.
pub fn hydrate_cache_from_path(
    weights: &TransformerWeights,
    cache: &mut ModelCache,
    hydrated_cache: &MongrelHydratedCache,
    req: &MongrelRequest,
    cfg: &MongrelConfig,
) -> Result<HydrationReport, ModelError> {
    if !cfg.enabled() {
        return Err(MongrelError::Disabled.into());
    }
    if req.page_path.as_os_str().is_empty() {
        return Err(MongrelError::Validation("page_path must not be empty".into()).into());
    }
    validate_cache_ready_for_hydration(cache, req.pos_offset as usize)?;

    let kv_mode = detect_cache_kv_mode(cache)?;
    let model_compat_digest = compute_model_compat_digest(weights, cache);
    let max_blob = resolve_max_mkkv_blob_bytes().map_err(MongrelError::from)?;
    let policy = merge_policy(&cfg.policy, req)?;
    let policy_static_digest = compute_policy_static_digest(cfg)?;
    let strict_disk_reverify = cfg.effective_strict_disk_reverify();

    let (pre_stat, pm_key) = if !strict_disk_reverify {
        let statted = open_and_stat_confined_bundle(&req.page_path, &cfg.allowed_dirs, max_blob)?;
        let key = PathMetaKey {
            allowed_dirs_digest: compute_allowed_dirs_digest(&cfg.allowed_dirs),
            tenant_id: req.tenant_id.clone().unwrap_or_default(),
            page_path: req.page_path.to_string_lossy().into_owned(),
            policy_static_digest: policy_static_digest.clone(),
        };
        match cfg.caches.inner.get_path_meta(&key) {
            Some(meta) if meta.bundle_id == statted.bundle_id => {
                let validated = validate_cached_meta_for_request(
                    cfg,
                    req,
                    &policy,
                    meta.format,
                    &meta.page_sha256,
                    meta.page_crc32,
                    meta.manifest.as_ref(),
                    meta.raw_sidecar_verified,
                )?;
                let hydrated_key = HydratedCacheKey {
                    model_compat_digest: model_compat_digest.clone(),
                    kv_mode,
                    page_sha256: meta.page_sha256.clone(),
                    page_crc32: meta.page_crc32,
                    format: meta.format,
                    pos_offset: validated.pos_offset,
                    captured_origin: validated.captured_origin,
                    rope_base_bits: validated.rope_base.map(f64::to_bits),
                    rope_dim: validated.rope_dim,
                    rope_style: validated.rope_style,
                };
                if let Some(cached) = hydrated_cache.lookup_hit_only(&hydrated_key) {
                    if cached.n_tokens != meta.n_tokens {
                        hydrated_cache.remove(&hydrated_key);
                        cfg.caches.inner.evict_stale_path_meta(&key);
                        return Err(MongrelError::Security(format!(
                            "TOCTOU cached n_tokens mismatch: {} != {}",
                            cached.n_tokens, meta.n_tokens
                        ))
                        .into());
                    }
                    if !verify_statted_bundle_unchanged(&statted, max_blob)? {
                        cfg.caches.inner.evict_stale_path_meta(&key);
                        return Err(MongrelError::Security(format!(
                            "confined bundle for '{}' changed before hydrated cache commit (TOCTOU)",
                            statted.page_leaf
                        ))
                        .into());
                    }
                    let report = commit_cached_hydrated_page(
                        weights,
                        cache,
                        &cached,
                        &validated.isolation_salt,
                    )?;
                    cfg.caches.inner.record_stat_path_hit();
                    return Ok(report);
                }
                // Hydrated cache miss: try verified-page digest cache before reading disk.
                // Stage first, then run closing stat verification immediately before commit.
                if let Some(digest_entry) = cfg.caches.inner.get_digest_hit_only(&meta.digest_key) {
                    let verified = materialize_verified_page_from_digest(&digest_entry, validated);
                    let report = hydrate_verified_with_cache(
                        weights,
                        cache,
                        hydrated_cache,
                        &verified,
                        digest_entry.page_crc32,
                        model_compat_digest,
                        kv_mode,
                        Some(&|| {
                            if !verify_statted_bundle_unchanged(&statted, max_blob)? {
                                cfg.caches.inner.evict_stale_path_meta(&key);
                                return Err(MongrelError::Security(format!(
                                    "confined bundle for '{}' changed before digest cache commit (TOCTOU)",
                                    statted.page_leaf
                                )));
                            }
                            Ok(())
                        }),
                    )?;
                    cfg.caches.inner.record_stat_path_hit();
                    return Ok(report);
                }
                // Evicted from both hydrated and digest caches -> fall back to disk read.
                cfg.caches.inner.record_stat_path_miss();
                cfg.caches.inner.remove_path_meta(&key);
            }
            Some(_) => {
                cfg.caches.inner.evict_stale_path_meta(&key);
            }
            None => {
                cfg.caches.inner.record_stat_path_miss();
            }
        }
        (Some(statted), Some(key))
    } else {
        (None, None)
    };

    let (verified, page_crc32) = load_page_from_confined_disk(
        pre_stat,
        max_blob,
        req,
        cfg,
        &policy,
        policy_static_digest,
        pm_key,
    )?;
    hydrate_verified_with_cache(
        weights,
        cache,
        hydrated_cache,
        &verified,
        page_crc32,
        model_compat_digest,
        kv_mode,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn hydrate_verified_with_cache(
    weights: &TransformerWeights,
    cache: &mut ModelCache,
    hydrated_cache: &MongrelHydratedCache,
    page: &VerifiedMongrelPage,
    page_crc32: u32,
    model_compat_digest: String,
    kv_mode: crate::mongrelkv_cache::HydratedKvMode,
    pre_commit_verify: Option<&dyn Fn() -> Result<(), MongrelError>>,
) -> Result<HydrationReport, ModelError> {
    let hydrated_key = HydratedCacheKey {
        model_compat_digest,
        kv_mode,
        page_sha256: page.page_sha256.clone(),
        page_crc32,
        format: page.format,
        pos_offset: page.pos_offset,
        captured_origin: page.captured_origin,
        rope_base_bits: page.rope_base.map(f64::to_bits),
        rope_dim: page.rope_dim,
        rope_style: page.rope_style,
    };
    if let Some(cached) = hydrated_cache.get_or_record_miss(&hydrated_key) {
        if cached.n_tokens != page.n_tokens {
            hydrated_cache.remove(&hydrated_key);
            return Err(MongrelError::Security(format!(
                "TOCTOU cached n_tokens mismatch: {} != {}",
                cached.n_tokens, page.n_tokens
            ))
            .into());
        }
        if let Some(check) = pre_commit_verify {
            check()?;
        }
        return commit_cached_hydrated_page(weights, cache, &cached, &page.isolation_salt);
    }
    let staged = Arc::new(stage_hydration_tensors(weights, cache, page)?);
    if let Some(check) = pre_commit_verify {
        check()?;
    }
    let report = commit_cached_hydrated_page(weights, cache, &staged, &page.isolation_salt)?;
    hydrated_cache.insert(hydrated_key, staged);
    Ok(report)
}

/// Returns `true` if `hydrated_cache` currently holds a pre-staged hydrated entry matching
/// the given model/cache geometry and verified page key without mutating telemetry counters.
#[allow(clippy::too_many_arguments)]
pub fn contains_hydrated_page(
    weights: &TransformerWeights,
    cache: &ModelCache,
    hydrated_cache: &MongrelHydratedCache,
    page_sha256: &str,
    page_crc32: u32,
    format: PageFormat,
    pos_offset: u32,
    captured_origin: u32,
    rope_base: Option<f64>,
    rope_dim: Option<u32>,
    rope_style: Option<RopeStyle>,
) -> Result<bool, MongrelError> {
    let kv_mode = detect_cache_kv_mode(cache)?;
    let key = HydratedCacheKey {
        model_compat_digest: compute_model_compat_digest(weights, cache),
        kv_mode,
        page_sha256: page_sha256.to_owned(),
        page_crc32,
        format,
        pos_offset,
        captured_origin,
        rope_base_bits: rope_base.map(f64::to_bits),
        rope_dim,
        rope_style,
    };
    Ok(hydrated_cache.contains_key(&key))
}

/// Transposes Lux head-major `[H_kv][T * D]` history slices into canonical token-major `[T, H_kv, D]`.
fn transpose_history_to_lhd(
    hist: &[Vec<f32>],
    seq_len: usize,
    h_kv: usize,
    head_dim: usize,
) -> Result<Vec<f32>, MongrelError> {
    if hist.len() != h_kv {
        return Err(MongrelError::Geometry(format!(
            "history head count {} != {h_kv}",
            hist.len()
        )));
    }
    let mut dst = vec![0.0f32; seq_len * h_kv * head_dim];
    for (h, head_vals) in hist.iter().enumerate() {
        if head_vals.len() != seq_len * head_dim {
            return Err(MongrelError::Geometry(format!(
                "history len for head {h} ({}) != seq_len * head_dim ({})",
                head_vals.len(),
                seq_len * head_dim
            )));
        }
        for t in 0..seq_len {
            let s = t * head_dim;
            let d = (t * h_kv + h) * head_dim;
            dst[d..d + head_dim].copy_from_slice(&head_vals[s..s + head_dim]);
        }
    }
    Ok(dst)
}

/// Transposes Lux DeltaNet state `[NV, DK, DV]` into canonical MHSP wire layout `[NV, DV, DK]`.
pub fn transpose_gdn_lux_to_wire(
    lux: &[f32],
    nv: usize,
    dv: usize,
    dk: usize,
) -> Result<Vec<f32>, MongrelError> {
    let expect = nv * dv * dk;
    if lux.len() != expect {
        return Err(MongrelError::Geometry(format!(
            "Lux DeltaNet state len {} != {expect}",
            lux.len()
        )));
    }
    check_finite(lux, "Lux DeltaNet state")?;
    let mut out = vec![0.0f32; expect];
    for h in 0..nv {
        let base = h * dv * dk;
        for iv in 0..dv {
            for ik in 0..dk {
                out[base + iv * dk + ik] = lux[base + ik * dv + iv];
            }
        }
    }
    Ok(out)
}

/// Converts Lux DeltaNet channel-major `conv_state` `[conv_dim, conv_kernel_size]` (active history
/// in `st[c, 1..conv_kernel_size]`) back to canonical MHSP tap-major `[dconv - 1, conv_dim]`.
pub fn convert_conv_lux_to_wire(
    lux: &[f32],
    conv_dim: usize,
    conv_kernel_size: usize,
) -> Result<Vec<f32>, MongrelError> {
    if conv_kernel_size == 0 {
        return Err(MongrelError::Geometry(
            "DeltaNet conv_kernel_size must be >= 1".into(),
        ));
    }
    let hist = conv_kernel_size - 1;
    let expect = conv_dim * conv_kernel_size;
    if lux.len() != expect {
        return Err(MongrelError::Geometry(format!(
            "Lux conv_state len {} != {expect}",
            lux.len()
        )));
    }
    check_finite(lux, "Lux conv_state")?;
    let mut out = vec![0.0f32; hist * conv_dim];
    for tap in 0..hist {
        for c in 0..conv_dim {
            out[tap * conv_dim + c] = lux[c * conv_kernel_size + (1 + tap)];
        }
    }
    Ok(out)
}

/// Extracts a canonical `MKKV` v1 or v2 binary page directly from a live `PhotonSemigroup`
/// `ModelCache` (with `track_history = true`), delegating encoding 100% to `mongrelkv`.
pub fn extract_mkkv_page(
    weights: &TransformerWeights,
    cache: &ModelCache,
    scope: MongrelKvScope,
    quant: KvQuantKind,
    mixed_v2_l23q8: bool,
) -> Result<Vec<u8>, MongrelError> {
    if scope.is_k_only_mla() {
        return Err(MongrelError::UnsupportedArchitecture(
            "extract_mkkv_page does not support generic_mla (scope_id=9) on Lux attention caches"
                .into(),
        ));
    }
    if matches!(
        quant,
        KvQuantKind::MlaInt4Group32Fwht | KvQuantKind::MlaInt4Group32FwhtB512
    ) {
        return Err(MongrelError::UnsupportedArchitecture(format!(
            "extract_mkkv_page does not support MLA quant '{}' on Lux attention caches",
            quant.as_str()
        )));
    }
    let profile = &weights.profile;
    let n_tokens = u32::try_from(cache.seq_len)
        .map_err(|_| MongrelError::Validation("seq_len overflows u32".into()))?;
    if n_tokens == 0 {
        return Err(MongrelError::Validation(
            "cannot extract MKKV from empty cache (seq_len == 0)".into(),
        ));
    }
    let h_kv = u16::try_from(profile.num_key_value_heads)
        .map_err(|_| MongrelError::Geometry("num_key_value_heads overflows u16".into()))?;
    let hd = u16::try_from(profile.head_dim)
        .map_err(|_| MongrelError::Geometry("head_dim overflows u16".into()))?;

    let target_lids: Vec<u16> = if scope == MongrelKvScope::GenericGlobal {
        let mut lids = Vec::new();
        for (lid, &kind) in profile.layer_types.iter().enumerate() {
            if kind == LayerKind::FullAttention {
                let lid_u16 = u16::try_from(lid)
                    .map_err(|_| MongrelError::Geometry("layer_id overflows u16".into()))?;
                lids.push(lid_u16);
            }
        }
        if lids.is_empty() || lids.len() > MKKV_MAX_GENERIC_LAYERS {
            return Err(MongrelError::Geometry(format!(
                "extract_mkkv_page generic_global global layer count ({}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}",
                lids.len()
            )));
        }
        lids
    } else {
        scope.layer_ids().to_vec()
    };

    let use_v2 = mixed_v2_l23q8 || quant.is_fwht();
    let mut layers = Vec::with_capacity(target_lids.len());
    for lid in target_lids {
        let lid_usize = usize::from(lid);
        let Some(lc) = cache.full_attn.get(&lid_usize) else {
            return Err(MongrelError::Geometry(format!(
                "cache missing FullAttn layer {lid} required by scope {}",
                scope.as_str()
            )));
        };
        let FullAttnLayerCache::PhotonSemigroup(ps) = lc else {
            return Err(MongrelError::UnsupportedArchitecture(
                "extract_mkkv_page requires PhotonSemigroup cache with track_history=true".into(),
            ));
        };
        let Some(hist) = ps.history_kv() else {
            return Err(MongrelError::Validation(
                "extract_mkkv_page requires track_history=true on PhotonSemigroup cache".into(),
            ));
        };
        let k_lhd = transpose_history_to_lhd(
            hist.k,
            cache.seq_len,
            profile.num_key_value_heads,
            profile.head_dim,
        )?;
        let v_lhd = transpose_history_to_lhd(
            hist.v,
            cache.seq_len,
            profile.num_key_value_heads,
            profile.head_dim,
        )?;
        let is_global = if scope == MongrelKvScope::GenericGlobal {
            true
        } else {
            MongrelKvScope::is_global_layer(lid)
        };
        if let Some(&kind) = profile.layer_types.get(lid_usize) {
            let expected_kind = if is_global {
                LayerKind::FullAttention
            } else {
                LayerKind::SlidingAttention
            };
            if kind != expected_kind {
                return Err(MongrelError::Geometry(format!(
                    "extract_mkkv_page layer {lid} model kind {kind:?} disagrees with MKKV scope is_global={is_global}"
                )));
            }
        }
        let layer_quant = if mixed_v2_l23q8 {
            if lid == 23 {
                KvQuantKind::Int8Group32
            } else {
                quant
            }
        } else {
            quant
        };
        let (k_data, v_data, k_scales_f16, v_scales_f16) =
            quantize_mkkv_layer_kv(&k_lhd, Some(&v_lhd), scope, layer_quant, n_tokens, h_kv, hd)?;
        layers.push(MkkvLayer {
            layer_id: lid,
            head_dim: hd,
            is_global,
            quant: use_v2.then_some(layer_quant),
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        });
    }
    let page = MkkvPage {
        scope,
        quant: if use_v2 { KvQuantKind::Bf16 } else { quant },
        group_size: if use_v2 { 0 } else { quant.group_size() },
        n_tokens,
        n_kv_heads: h_kv,
        is_mixed_v2: use_v2,
        layers,
    };
    if use_v2 {
        encode_mkkv_v2_with_options(&page, false).map_err(MongrelError::from)
    } else {
        encode_mkkv_v1_with_options(&page, false).map_err(MongrelError::from)
    }
}

/// Extracts a canonical `MHSP` v1 or v2 binary page from a live `Qwen35Hybrid` `ModelCache`
/// (with `PhotonSemigroup` `track_history = true`), delegating encoding 100% to `mongrelkv`.
pub fn extract_mhsp_page(
    weights: &TransformerWeights,
    cache: &ModelCache,
    prefix_tokens: &[u32],
    kv_q8: bool,
    rec_quant: HybridRecurrentQuant,
) -> Result<Vec<u8>, MongrelError> {
    let profile = &weights.profile;
    if profile.arch != ArchKind::Qwen35Hybrid
        || profile.layer_types.contains(&LayerKind::SlidingAttention)
    {
        return Err(MongrelError::UnsupportedArchitecture(format!(
            "extract_mhsp_page requires Qwen35Hybrid without SWA layers, got {:?}",
            profile.arch
        )));
    }
    if cache.seq_len == 0 || prefix_tokens.len() != cache.seq_len {
        return Err(MongrelError::Validation(format!(
            "extract_mhsp_page requires non-empty prefix_tokens ({}) matching cache.seq_len ({})",
            prefix_tokens.len(),
            cache.seq_len
        )));
    }
    let n_pos = u32::try_from(cache.seq_len)
        .map_err(|_| MongrelError::Validation("seq_len overflows u32".into()))?;
    let first_dn = weights
        .layers
        .iter()
        .find_map(|l| match &l.attn {
            LayerAttnWeights::DeltaNet(dn) => Some(dn.as_ref()),
            LayerAttnWeights::Full(_) => None,
        })
        .ok_or_else(|| {
            MongrelError::UnsupportedArchitecture("model has no DeltaNet layers for MHSP".into())
        })?;
    for (lid, blk) in weights.layers.iter().enumerate() {
        if let LayerAttnWeights::DeltaNet(dn) = &blk.attn {
            if dn.conv_weight.is_none() {
                return Err(MongrelError::Geometry(format!(
                    "extract_mhsp_page layer {lid} missing DeltaNet conv_weight"
                )));
            }
            if dn.num_k_heads != first_dn.num_k_heads
                || dn.num_v_heads != first_dn.num_v_heads
                || dn.k_head_dim != first_dn.k_head_dim
                || dn.v_head_dim != first_dn.v_head_dim
                || dn.conv_kernel_size != first_dn.conv_kernel_size
            {
                return Err(MongrelError::Geometry(format!(
                    "extract_mhsp_page layer {lid} DeltaNet geometry disagrees with layer header"
                )));
            }
        }
    }

    let mut tok_hist = Vec::with_capacity(prefix_tokens.len());
    let mut tok_bytes = Vec::with_capacity(prefix_tokens.len() * 4);
    for &t in prefix_tokens {
        if (t as usize) >= profile.vocab_size {
            return Err(MongrelError::Validation(format!(
                "prefix token id {t} out of vocab range [0, {})",
                profile.vocab_size
            )));
        }
        let ti = i32::try_from(t)
            .map_err(|_| MongrelError::Validation("prefix token id overflows i32".into()))?;
        tok_hist.push(ti);
        tok_bytes.extend_from_slice(&ti.to_le_bytes());
    }
    let prefix_sha_hex = sha256_hex(&tok_bytes);
    let prefix_sha = parse_hex_32(&prefix_sha_hex, "prefix_token_sha256")?;

    let mut n_qsa = 0u32;
    let mut n_gdn = 0u32;
    let mut layer_entries = Vec::with_capacity(weights.layers.len());
    for (lid, blk) in weights.layers.iter().enumerate() {
        let lid_u16 = u16::try_from(lid)
            .map_err(|_| MongrelError::Geometry("layer_id overflows u16".into()))?;
        match &blk.attn {
            LayerAttnWeights::DeltaNet(_) => {
                let dn = cache.deltanet.get(&lid).ok_or_else(|| {
                    MongrelError::Geometry(format!("missing DeltaNet state for layer {lid}"))
                })?;
                let conv_wire =
                    convert_conv_lux_to_wire(&dn.conv_state, dn.conv_dim, dn.conv_kernel_size)?;
                let state_wire = transpose_gdn_lux_to_wire(
                    &dn.recurrent_state,
                    dn.dims.num_v_heads,
                    dn.dims.v_head_dim,
                    dn.dims.k_head_dim,
                )?;
                layer_entries.push(Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: lid_u16,
                        layer_type: MHSP_LAYER_TYPE_GDN,
                        presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                        reserved: 0,
                        pool_stride: 1,
                        n_pool: n_pos,
                    },
                    k_bytes: None,
                    v_bytes: None,
                    indexer: None,
                    gdn: Some(Qwen4GdnState {
                        conv_state: Some(conv_wire),
                        state: Some(state_wire),
                    }),
                });
                n_gdn += 1;
            }
            LayerAttnWeights::Full(_) => {
                let lc = cache.full_attn.get(&lid).ok_or_else(|| {
                    MongrelError::Geometry(format!("missing FullAttn cache for layer {lid}"))
                })?;
                let FullAttnLayerCache::PhotonSemigroup(ps) = lc else {
                    return Err(MongrelError::UnsupportedArchitecture(
                        "extract_mhsp_page requires PhotonSemigroup cache with track_history=true"
                            .into(),
                    ));
                };
                let Some(hist) = ps.history_kv() else {
                    return Err(MongrelError::Validation(
                        "extract_mhsp_page requires track_history=true on PhotonSemigroup cache"
                            .into(),
                    ));
                };
                let k_lhd = transpose_history_to_lhd(
                    hist.k,
                    cache.seq_len,
                    profile.num_key_value_heads,
                    profile.head_dim,
                )?;
                let v_lhd = transpose_history_to_lhd(
                    hist.v,
                    cache.seq_len,
                    profile.num_key_value_heads,
                    profile.head_dim,
                )?;
                let (k_bytes, v_bytes) = if kv_q8 {
                    (
                        quantize_f32_to_q8_0_bytes(&k_lhd, "MHSP K")?,
                        quantize_f32_to_q8_0_bytes(&v_lhd, "MHSP V")?,
                    )
                } else {
                    (
                        quantize_f32_to_f16_bytes(&k_lhd, "MHSP K")?,
                        quantize_f32_to_f16_bytes(&v_lhd, "MHSP V")?,
                    )
                };
                layer_entries.push(Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: lid_u16,
                        layer_type: MHSP_LAYER_TYPE_QSA,
                        presence: MHSP_PRESENCE_KV,
                        reserved: 0,
                        pool_stride: 1,
                        n_pool: n_pos,
                    },
                    k_bytes: Some(k_bytes),
                    v_bytes: Some(v_bytes),
                    indexer: None,
                    gdn: None,
                });
                n_qsa += 1;
            }
        }
    }

    let kv_type = Qwen4KvType::from_u8(if kv_q8 {
        MHSP_KV_TYPE_Q8_0
    } else {
        MHSP_KV_TYPE_F16
    })?;
    let page = Qwen4StatePage {
        envelope: HybridEnvelope::new_with_quant(
            HybridFamily::Qwen4,
            n_pos,
            profile.max_position_embeddings as u32,
            [0u8; 32],
            [0u8; 32],
            [0u8; 32],
            prefix_sha,
            rec_quant,
        ),
        header: Qwen4Header {
            hidden: profile.hidden_size as u32,
            n_layers: weights.layers.len() as u32,
            n_qsa,
            n_gdn,
            n_kv_heads: profile.num_key_value_heads as u32,
            head_dim: profile.head_dim as u32,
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
            vocab: profile.vocab_size as u32,
            kv_type,
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        },
        tok_hist,
        ple_conv: Vec::new(),
        layers: layer_entries,
        last_h_nextn: vec![0.0f32; profile.hidden_size],
    };
    page.encode().map_err(MongrelError::from)
}
