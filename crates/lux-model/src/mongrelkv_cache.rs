//! TOCTOU-safe stat-verified path-metadata, verified-page digest, and hydrated-tensor
//! LRU caches for Lux MongrelKV (`#![forbid(unsafe_code)]`).

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use mongrelkv::security::{
    constant_time_eq, open_confined_regular_file, parse_hex_32, sha256_hex,
    try_compute_prefix_cache_isolation_salt, MAX_MANIFEST_BYTES,
};
use mongrelkv::{
    resolve_max_mkkv_decoded_bytes, MemoryPageManifest, PageFormat, PageSecurityPolicy, RopeStyle,
};

use crate::forward::{FullAttnLayerCache, LayerAttnWeights, ModelCache, TransformerWeights};
use crate::mongrelkv::{
    MongrelConfig, MongrelError, MongrelPayload, MongrelRequest, VerifiedMongrelPage,
};

/// Default max entries in the bounded verified-page digest LRU cache.
pub const DEFAULT_DIGEST_CACHE_MAX_ENTRIES: usize = 64;
/// Default max bytes in the bounded verified-page digest LRU cache (`512 MiB`).
pub const DEFAULT_DIGEST_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;
/// Default max entries in the TOCTOU-safe stat-verified path-metadata LRU cache.
/// Stores only lightweight file stat identities and digest summaries (never raw blobs).
pub const DEFAULT_PATH_META_CACHE_MAX_ENTRIES: usize = 1024;
/// Default max metadata bytes in the TOCTOU-safe stat-verified path-metadata LRU cache (`16 MiB`).
pub const DEFAULT_PATH_META_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Default max entries in the bounded hydrated KV/DeltaNet tensor LRU cache.
pub const DEFAULT_HYDRATED_CACHE_MAX_ENTRIES: usize = 16;
/// Default max bytes in the bounded hydrated KV/DeltaNet tensor LRU cache (`512 MiB`).
pub const DEFAULT_HYDRATED_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;

/// POSIX file identity captured via descriptor-pinned `openat(O_NOFOLLOW)` + `fstat(fd)`.
/// Includes `ctime` alongside `mtime` so same-size in-place overwrites with restored `mtime`
/// invalidate cached metadata on filesystems with sub-second monotonic `ctime`.
/// For deployments that require defense against same-tick in-place overwrites on coarse-clock
/// filesystems, enable `strict_disk_reverify` (`--mongrel-kv-strict-disk-reverify` or
/// `MONGRELKV_STRICT_DISK_REVERIFY=1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileStatIdentity {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
    pub ctime_sec: i64,
    pub ctime_nsec: i64,
}

/// Complete stat identity for a confined MongrelKV page plus its parent directory `(dev, ino)`
/// and optional sidecars.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BundleStatIdentity {
    pub parent_dev: u64,
    pub parent_ino: u64,
    pub page: FileStatIdentity,
    pub manifest: Option<FileStatIdentity>,
    pub raw: Option<FileStatIdentity>,
}

/// Live telemetry counters for [`MongrelConfig`] path-metadata and verified-page digest caches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MongrelCacheStats {
    pub digest_hits: u64,
    pub digest_misses: u64,
    pub stat_path_hits: u64,
    pub stat_path_misses: u64,
    pub stat_path_stale_evictions: u64,
    pub disk_reads: u64,
    pub digest_entries: usize,
    pub digest_bytes: usize,
    pub path_meta_entries: usize,
}

/// Live telemetry counters for [`MongrelHydratedCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MongrelHydratedCacheStats {
    pub hydrated_hits: u64,
    pub hydrated_misses: u64,
    pub hydrated_evictions: u64,
    pub hydrated_entries: usize,
    pub hydrated_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PathMetaKey {
    pub(crate) allowed_dirs_digest: String,
    pub(crate) tenant_id: String,
    pub(crate) page_path: String,
    pub(crate) policy_static_digest: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VerificationDigestKey {
    pub(crate) page_sha256: String,
    pub(crate) page_crc32: u32,
    pub(crate) manifest_sha256: Option<String>,
    pub(crate) raw_sha256: Option<String>,
    pub(crate) policy_static_digest: String,
}

/// Lightweight path-metadata entry for TOCTOU-safe stat-verified fast paths.
/// Intentionally stores zero raw page bytes.
#[derive(Clone, Debug)]
pub(crate) struct PathMetaCacheEntry {
    pub(crate) bundle_id: BundleStatIdentity,
    pub(crate) rel_page_path: String,
    pub(crate) resolved_path: String,
    pub(crate) canonical_path: Option<String>,
    pub(crate) digest_key: VerificationDigestKey,
    pub(crate) format: PageFormat,
    pub(crate) page_sha256: String,
    pub(crate) page_crc32: u32,
    pub(crate) n_tokens: u32,
    pub(crate) manifest: Option<MemoryPageManifest>,
    pub(crate) raw_sidecar_verified: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct VerifiedDigestCacheEntry {
    pub(crate) format: PageFormat,
    pub(crate) page_sha256: String,
    pub(crate) page_crc32: u32,
    pub(crate) n_tokens: u32,
    pub(crate) manifest: Option<MemoryPageManifest>,
    pub(crate) raw_sidecar_verified: bool,
    pub(crate) payload: Arc<MongrelPayload>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum HydratedKvMode {
    PhotonSemigroup,
    Ragged,
    None,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HydratedCacheKey {
    pub(crate) model_compat_digest: String,
    pub(crate) kv_mode: HydratedKvMode,
    pub(crate) page_sha256: String,
    pub(crate) page_crc32: u32,
    pub(crate) format: PageFormat,
    pub(crate) pos_offset: u32,
    pub(crate) captured_origin: u32,
    pub(crate) rope_base_bits: Option<u64>,
    pub(crate) rope_dim: Option<u32>,
    pub(crate) rope_style: Option<RopeStyle>,
}

#[derive(Clone, Debug)]
pub(crate) enum CachedStagedKv {
    Photon { k_rot: Vec<f32>, v: Vec<f32> },
    Ragged { k_pre: Vec<f64>, v_f64: Vec<f64> },
}

impl CachedStagedKv {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Photon { k_rot, v } => {
                (k_rot.capacity() + v.capacity()) * std::mem::size_of::<f32>()
            }
            Self::Ragged { k_pre, v_f64 } => {
                (k_pre.capacity() + v_f64.capacity()) * std::mem::size_of::<f64>()
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CachedStagedDeltaNet {
    pub(crate) layer_id: usize,
    pub(crate) recurrent_state: Vec<f32>,
    pub(crate) conv_state: Vec<f32>,
}

impl CachedStagedDeltaNet {
    fn resident_bytes(&self) -> usize {
        (self.recurrent_state.capacity() + self.conv_state.capacity()) * std::mem::size_of::<f32>()
    }
}

/// Pre-dequantized, pre-rebased, pre-transposed tensors ready for zero-decode atomic commit.
#[derive(Clone, Debug)]
pub(crate) struct CachedHydratedPage {
    pub(crate) format: PageFormat,
    pub(crate) n_tokens: u32,
    pub(crate) pos_offset: u32,
    pub(crate) staged_kv: Vec<(usize, CachedStagedKv)>,
    pub(crate) staged_dn: Vec<CachedStagedDeltaNet>,
    pub(crate) attn_layers: Vec<usize>,
    pub(crate) skipped_swa_layers: Vec<usize>,
    pub(crate) deltanet_layers: Vec<usize>,
    pub(crate) resident_bytes: usize,
}

impl CachedHydratedPage {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        format: PageFormat,
        n_tokens: u32,
        pos_offset: u32,
        staged_kv: Vec<(usize, CachedStagedKv)>,
        staged_dn: Vec<CachedStagedDeltaNet>,
        attn_layers: Vec<usize>,
        skipped_swa_layers: Vec<usize>,
        deltanet_layers: Vec<usize>,
    ) -> Self {
        let kv_bytes: usize = staged_kv
            .iter()
            .map(|(_, s)| s.resident_bytes())
            .fold(0usize, usize::saturating_add);
        let dn_bytes: usize = staged_dn
            .iter()
            .map(CachedStagedDeltaNet::resident_bytes)
            .fold(0usize, usize::saturating_add);
        let meta_vecs = attn_layers
            .capacity()
            .saturating_add(skipped_swa_layers.capacity())
            .saturating_add(deltanet_layers.capacity())
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(
                staged_kv
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(usize, CachedStagedKv)>()),
            )
            .saturating_add(
                staged_dn
                    .capacity()
                    .saturating_mul(std::mem::size_of::<CachedStagedDeltaNet>()),
            );
        let resident_bytes = std::mem::size_of::<Self>()
            .saturating_add(kv_bytes)
            .saturating_add(dn_bytes)
            .saturating_add(meta_vecs);
        Self {
            format,
            n_tokens,
            pos_offset,
            staged_kv,
            staged_dn,
            attn_layers,
            skipped_swa_layers,
            deltanet_layers,
            resident_bytes,
        }
    }
}

struct BoundedLru<K, V> {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    evictions: u64,
    entries: HashMap<K, (V, usize)>,
    order: VecDeque<K>,
}

impl<K, V> BoundedLru<K, V>
where
    K: Eq + std::hash::Hash + Clone,
    V: Clone,
{
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            total_bytes: 0,
            evictions: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn contains_key(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    fn get_cloned(&mut self, key: &K) -> Option<V> {
        let val = self.entries.get(key)?.0.clone();
        if self.order.back() != Some(key) {
            self.order.retain(|k| k != key);
            self.order.push_back(key.clone());
        }
        Some(val)
    }

    fn insert(&mut self, key: K, val: V, bytes: usize) {
        if let Some((_, prev_bytes)) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev_bytes);
            self.order.retain(|k| k != &key);
        }
        if bytes > self.max_bytes {
            return;
        }
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, evicted_bytes)) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted_bytes);
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        self.entries.insert(key.clone(), (val, bytes));
        self.order.push_back(key);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
    }

    fn remove(&mut self, key: &K) -> Option<V> {
        let (val, prev_bytes) = self.entries.remove(key)?;
        self.total_bytes = self.total_bytes.saturating_sub(prev_bytes);
        self.order.retain(|k| k != key);
        Some(val)
    }

    fn retain<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&K, &V) -> bool,
    {
        let mut total_bytes = 0usize;
        self.entries.retain(|k, (v, bytes)| {
            let keep = predicate(k, v);
            if keep {
                total_bytes = total_bytes.saturating_add(*bytes);
            }
            keep
        });
        let entries = &self.entries;
        self.order.retain(|k| entries.contains_key(k));
        self.total_bytes = total_bytes;
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }
}

pub(crate) struct MongrelVerificationCaches {
    digest: Mutex<BoundedLru<VerificationDigestKey, VerifiedDigestCacheEntry>>,
    path_meta: Mutex<BoundedLru<PathMetaKey, PathMetaCacheEntry>>,
    digest_hits: AtomicU64,
    digest_misses: AtomicU64,
    stat_path_hits: AtomicU64,
    stat_path_misses: AtomicU64,
    stat_path_stale_evictions: AtomicU64,
    disk_reads: AtomicU64,
}

impl Default for MongrelVerificationCaches {
    fn default() -> Self {
        Self {
            digest: Mutex::new(BoundedLru::new(
                DEFAULT_DIGEST_CACHE_MAX_ENTRIES,
                DEFAULT_DIGEST_CACHE_MAX_BYTES,
            )),
            path_meta: Mutex::new(BoundedLru::new(
                DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
                DEFAULT_PATH_META_CACHE_MAX_BYTES,
            )),
            digest_hits: AtomicU64::new(0),
            digest_misses: AtomicU64::new(0),
            stat_path_hits: AtomicU64::new(0),
            stat_path_misses: AtomicU64::new(0),
            stat_path_stale_evictions: AtomicU64::new(0),
            disk_reads: AtomicU64::new(0),
        }
    }
}

impl MongrelVerificationCaches {
    pub(crate) fn invalidate_digest_cache(&self) {
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }

    pub(crate) fn invalidate_path_meta(&self) {
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }

    pub(crate) fn invalidate_path_meta_for_path(&self, path: &Path, allowed_dirs: &[PathBuf]) {
        use std::collections::HashSet;
        let mut candidates = HashSet::new();
        candidates.insert(path.to_string_lossy().into_owned());
        if let Ok(canon) = fs::canonicalize(path) {
            candidates.insert(canon.to_string_lossy().into_owned());
        }
        if path.is_relative() {
            for allowed in allowed_dirs {
                let joined = allowed.join(path);
                candidates.insert(joined.to_string_lossy().into_owned());
                if let Ok(canon) = fs::canonicalize(&joined) {
                    candidates.insert(canon.to_string_lossy().into_owned());
                }
            }
        } else {
            for allowed in allowed_dirs {
                if let Ok(rel) = path.strip_prefix(allowed) {
                    candidates.insert(rel.to_string_lossy().into_owned());
                }
                if let Ok(canon_root) = fs::canonicalize(allowed) {
                    if let Ok(rel) = path.strip_prefix(&canon_root) {
                        candidates.insert(rel.to_string_lossy().into_owned());
                    }
                    if let Ok(canon_path) = fs::canonicalize(path) {
                        if let Ok(rel) = canon_path.strip_prefix(&canon_root) {
                            candidates.insert(rel.to_string_lossy().into_owned());
                        }
                    }
                }
            }
        }
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|k, v| {
            if candidates.contains(&k.page_path)
                || candidates.contains(&v.rel_page_path)
                || candidates.contains(&v.resolved_path)
            {
                return false;
            }
            if let Some(ref vc) = v.canonical_path {
                if candidates.contains(vc) {
                    return false;
                }
            }
            true
        });
    }

    pub(crate) fn invalidate_path_meta_for_tenant(&self, tenant_id: &str) {
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|k, _| k.tenant_id != tenant_id);
    }

    pub(crate) fn get_path_meta(&self, key: &PathMetaKey) -> Option<PathMetaCacheEntry> {
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get_cloned(key)
    }

    pub(crate) fn insert_path_meta(&self, key: PathMetaKey, entry: PathMetaCacheEntry) {
        let est_bytes = estimate_path_meta_entry_bytes(&key, &entry);
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, entry, est_bytes);
    }

    pub(crate) fn remove_path_meta(&self, key: &PathMetaKey) -> bool {
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(key).is_some()
    }

    pub(crate) fn evict_stale_path_meta(&self, key: &PathMetaKey) {
        if self.remove_path_meta(key) {
            self.stat_path_stale_evictions
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_stat_path_hit(&self) {
        self.stat_path_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_stat_path_miss(&self) {
        self.stat_path_misses.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_disk_read(&self) {
        self.disk_reads.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn get_digest_hit_only(
        &self,
        key: &VerificationDigestKey,
    ) -> Option<VerifiedDigestCacheEntry> {
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hit = guard.get_cloned(key);
        drop(guard);
        if hit.is_some() {
            self.digest_hits.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    pub(crate) fn get_by_digest(
        &self,
        key: &VerificationDigestKey,
    ) -> Option<VerifiedDigestCacheEntry> {
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hit = guard.get_cloned(key);
        drop(guard);
        if hit.is_some() {
            self.digest_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.digest_misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    pub(crate) fn insert_digest(
        &self,
        key: VerificationDigestKey,
        entry: VerifiedDigestCacheEntry,
        bytes: usize,
    ) {
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, entry, bytes);
    }

    pub(crate) fn stats(&self) -> MongrelCacheStats {
        let (digest_entries, digest_bytes) = {
            let guard = self
                .digest
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (guard.len(), guard.total_bytes)
        };
        let path_meta_entries = {
            let guard = self
                .path_meta
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.len()
        };
        MongrelCacheStats {
            digest_hits: self.digest_hits.load(Ordering::Relaxed),
            digest_misses: self.digest_misses.load(Ordering::Relaxed),
            stat_path_hits: self.stat_path_hits.load(Ordering::Relaxed),
            stat_path_misses: self.stat_path_misses.load(Ordering::Relaxed),
            stat_path_stale_evictions: self.stat_path_stale_evictions.load(Ordering::Relaxed),
            disk_reads: self.disk_reads.load(Ordering::Relaxed),
            digest_entries,
            digest_bytes,
            path_meta_entries,
        }
    }
}

/// Shared, opaque handle to [`MongrelConfig`]'s bounded verification and stat-verified
/// path-metadata caches.
#[derive(Clone, Default)]
pub struct MongrelCacheHandle {
    pub(crate) inner: Arc<MongrelVerificationCaches>,
}

impl fmt::Debug for MongrelCacheHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MongrelCacheHandle")
            .field("stats", &self.inner.stats())
            .finish()
    }
}

struct HydratedCacheInner {
    lru: BoundedLru<HydratedCacheKey, Arc<CachedHydratedPage>>,
    hits: u64,
    misses: u64,
}

/// Bounded true-LRU hydrated tensor cache storing pre-dequantized, pre-rebased,
/// pre-transposed KV and DeltaNet states for zero-decode, zero-read repeat hydration.
#[derive(Clone)]
pub struct MongrelHydratedCache {
    inner: Arc<Mutex<HydratedCacheInner>>,
}

impl Default for MongrelHydratedCache {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for MongrelHydratedCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MongrelHydratedCache")
            .field("stats", &self.stats())
            .finish()
    }
}

impl MongrelHydratedCache {
    pub fn new() -> Self {
        Self::with_limits(
            DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
            DEFAULT_HYDRATED_CACHE_MAX_BYTES,
        )
    }

    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(HydratedCacheInner {
                lru: BoundedLru::new(max_entries, max_bytes),
                hits: 0,
                misses: 0,
            })),
        }
    }

    pub fn clear(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.lru.clear();
    }

    pub fn stats(&self) -> MongrelHydratedCacheStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        MongrelHydratedCacheStats {
            hydrated_hits: guard.hits,
            hydrated_misses: guard.misses,
            hydrated_evictions: guard.lru.evictions,
            hydrated_entries: guard.lru.len(),
            hydrated_bytes: guard.lru.total_bytes,
        }
    }

    pub(crate) fn contains_key(&self, key: &HydratedCacheKey) -> bool {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.lru.contains_key(key)
    }

    pub(crate) fn lookup_hit_only(
        &self,
        key: &HydratedCacheKey,
    ) -> Option<Arc<CachedHydratedPage>> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hit = guard.lru.get_cloned(key);
        if hit.is_some() {
            guard.hits = guard.hits.saturating_add(1);
        }
        hit
    }

    pub(crate) fn get_or_record_miss(
        &self,
        key: &HydratedCacheKey,
    ) -> Option<Arc<CachedHydratedPage>> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(hit) = guard.lru.get_cloned(key) {
            guard.hits = guard.hits.saturating_add(1);
            Some(hit)
        } else {
            guard.misses = guard.misses.saturating_add(1);
            None
        }
    }

    pub(crate) fn remove(&self, key: &HydratedCacheKey) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.lru.remove(key);
    }

    pub(crate) fn insert(&self, key: HydratedCacheKey, entry: Arc<CachedHydratedPage>) {
        let key_bytes = std::mem::size_of::<HydratedCacheKey>()
            .saturating_add(key.model_compat_digest.capacity())
            .saturating_add(key.page_sha256.capacity());
        let bytes = entry.resident_bytes.saturating_add(key_bytes);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.lru.insert(key, entry, bytes);
    }
}

pub(crate) fn env_flag_truthy(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

pub(crate) fn compute_allowed_dirs_digest(dirs: &[PathBuf]) -> String {
    let mut buf = Vec::new();
    buf.extend_from_slice(&(dirs.len() as u64).to_le_bytes());
    for d in dirs {
        let s = d.to_string_lossy();
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    sha256_hex(&buf)
}

/// Deterministic SHA-256 over all static server policy knobs (including `sha256(hmac_key)` and
/// decoded byte ceiling) so cloned/mutated `MongrelConfig` instances never share stale entries.
pub(crate) fn compute_policy_static_digest(cfg: &MongrelConfig) -> Result<String, MongrelError> {
    let pol = &cfg.policy;
    let max_decoded = resolve_max_mkkv_decoded_bytes()?;
    let mut buf = Vec::with_capacity(256);
    let push_opt_hex = |b: &mut Vec<u8>, s: Option<&str>| match s {
        Some(v) => {
            let norm = v.trim().to_ascii_lowercase();
            b.push(1);
            b.extend_from_slice(&(norm.len() as u64).to_le_bytes());
            b.extend_from_slice(norm.as_bytes());
        }
        None => b.push(0),
    };
    let push_opt_exact = |b: &mut Vec<u8>, s: Option<&str>| match s {
        Some(v) => {
            b.push(1);
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
        }
        None => b.push(0),
    };
    buf.extend_from_slice(&(max_decoded as u64).to_le_bytes());
    match pol.expected_crc32 {
        Some(c) => {
            buf.push(1);
            buf.extend_from_slice(&c.to_le_bytes());
        }
        None => buf.push(0),
    }
    push_opt_hex(&mut buf, pol.expected_sha256.as_deref());
    push_opt_hex(&mut buf, pol.expected_system_prompt_sha256.as_deref());
    push_opt_hex(&mut buf, pol.expected_base_fingerprint.as_deref());
    buf.push(match pol.expected_is_oscar_rv_folded {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    });
    push_opt_exact(&mut buf, pol.expected_model_fingerprint.as_deref());
    push_opt_exact(&mut buf, pol.expected_tokenizer_fingerprint.as_deref());
    push_opt_exact(&mut buf, pol.expected_adapter_fingerprint.as_deref());
    push_opt_hex(&mut buf, pol.expected_prefix_token_sha256.as_deref());
    match pol.manifest_hmac_key.as_deref() {
        Some(k) => {
            let hash = sha256_hex(k);
            buf.push(1);
            b_push_len_prefixed(&mut buf, hash.as_bytes());
        }
        None => buf.push(0),
    }
    for flag in [
        pol.require_manifest,
        pol.require_system_prompt_sha256,
        pol.require_base_fingerprint,
        pol.require_checksum,
        pol.require_complete_hybrid_contract,
    ] {
        buf.push(u8::from(flag));
    }
    match pol.expected_principal_scope {
        Some((t, p)) => {
            buf.push(1);
            buf.extend_from_slice(&t.to_le_bytes());
            buf.extend_from_slice(&p.to_le_bytes());
        }
        None => buf.push(0),
    }
    for opt_u64 in [pol.min_policy_generation, pol.min_transaction_generation] {
        match opt_u64 {
            Some(v) => {
                buf.push(1);
                buf.extend_from_slice(&v.to_le_bytes());
            }
            None => buf.push(0),
        }
    }
    buf.push(u8::from(pol.current_unix_ts.is_some()));
    Ok(sha256_hex(&buf))
}

pub(crate) fn detect_cache_kv_mode(cache: &ModelCache) -> Result<HydratedKvMode, MongrelError> {
    let mut mode = HydratedKvMode::None;
    for layer_cache in cache.full_attn.values() {
        let cur = match layer_cache {
            FullAttnLayerCache::PhotonSemigroup(_) => HydratedKvMode::PhotonSemigroup,
            FullAttnLayerCache::Ragged(_) => HydratedKvMode::Ragged,
        };
        if mode == HydratedKvMode::None {
            mode = cur;
        } else if mode != cur {
            return Err(MongrelError::Validation(
                "heterogeneous FullAttnLayerCache variants inside one ModelCache are unsupported"
                    .into(),
            ));
        }
    }
    Ok(mode)
}

pub(crate) fn compute_model_compat_digest(
    weights: &TransformerWeights,
    cache: &ModelCache,
) -> String {
    let p = &weights.profile;
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(format!("{:?}", p.arch).as_bytes());
    buf.push(0);
    buf.extend_from_slice(&(weights.layers.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(p.num_key_value_heads as u64).to_le_bytes());
    buf.extend_from_slice(&(p.head_dim as u64).to_le_bytes());
    buf.extend_from_slice(&(p.rotary_dim as u64).to_le_bytes());
    buf.extend_from_slice(&p.rope_theta.to_bits().to_le_bytes());
    buf.extend_from_slice(&(p.sliding_window as u64).to_le_bytes());
    buf.extend_from_slice(&(p.max_position_embeddings as u64).to_le_bytes());
    buf.extend_from_slice(&(p.hidden_size as u64).to_le_bytes());
    buf.extend_from_slice(&(p.vocab_size as u64).to_le_bytes());
    buf.extend_from_slice(&(p.hc_mult as u64).to_le_bytes());
    buf.push(u8::from(p.is_looped()));
    buf.push(u8::from(p.is_moe()));
    match p.yarn_factor {
        Some(f) => {
            buf.push(1);
            buf.extend_from_slice(&f.to_bits().to_le_bytes());
        }
        None => buf.push(0),
    }
    match p.sparse_index_topk {
        Some(k) => {
            buf.push(1);
            buf.extend_from_slice(&(k as u64).to_le_bytes());
        }
        None => buf.push(0),
    }
    for kind in &p.layer_types {
        buf.extend_from_slice(format!("{kind:?}").as_bytes());
        buf.push(0);
    }
    for (lid, layer) in weights.layers.iter().enumerate() {
        buf.extend_from_slice(&(lid as u64).to_le_bytes());
        match &layer.attn {
            LayerAttnWeights::Full(_) => buf.push(1),
            LayerAttnWeights::DeltaNet(dn) => {
                buf.push(2);
                buf.extend_from_slice(&(dn.num_k_heads as u64).to_le_bytes());
                buf.extend_from_slice(&(dn.num_v_heads as u64).to_le_bytes());
                buf.extend_from_slice(&(dn.k_head_dim as u64).to_le_bytes());
                buf.extend_from_slice(&(dn.v_head_dim as u64).to_le_bytes());
                buf.extend_from_slice(&(dn.conv_kernel_size as u64).to_le_bytes());
                buf.push(u8::from(dn.conv_weight.is_some()));
            }
        }
    }
    buf.extend_from_slice(&(cache.spec.head_dim as u64).to_le_bytes());
    buf.extend_from_slice(&(cache.spec.rotary_dim as u64).to_le_bytes());
    buf.extend_from_slice(&cache.spec.rope_theta.to_bits().to_le_bytes());
    buf.extend_from_slice(&(cache.omega.len() as u64).to_le_bytes());
    for &w in &cache.omega {
        buf.extend_from_slice(&w.to_bits().to_le_bytes());
    }
    // Bind live `ModelCache` layer-map membership (sorted explicitly so the digest is
    // container-order independent) so a hand-mutated subset cache can never alias an entry
    // staged for a different layer map.
    let mut fa_layers: Vec<(usize, u8)> = cache
        .full_attn
        .iter()
        .map(|(&lid, layer_cache)| {
            let tag = match layer_cache {
                FullAttnLayerCache::PhotonSemigroup(_) => 1u8,
                FullAttnLayerCache::Ragged(_) => 2u8,
            };
            (lid, tag)
        })
        .collect();
    fa_layers.sort_unstable();
    buf.extend_from_slice(&(fa_layers.len() as u64).to_le_bytes());
    for (lid, tag) in fa_layers {
        buf.extend_from_slice(&(lid as u64).to_le_bytes());
        buf.push(tag);
    }
    let mut dn_layers: Vec<(usize, usize, usize, usize, usize, usize, usize)> = cache
        .deltanet
        .iter()
        .map(|(&lid, dn)| {
            (
                lid,
                dn.dims.num_k_heads,
                dn.dims.num_v_heads,
                dn.dims.k_head_dim,
                dn.dims.v_head_dim,
                dn.conv_dim,
                dn.conv_kernel_size,
            )
        })
        .collect();
    dn_layers.sort_unstable();
    buf.extend_from_slice(&(dn_layers.len() as u64).to_le_bytes());
    for (lid, nk, nv, dk, dv, cdim, ksz) in dn_layers {
        buf.extend_from_slice(&(lid as u64).to_le_bytes());
        buf.extend_from_slice(&(nk as u64).to_le_bytes());
        buf.extend_from_slice(&(nv as u64).to_le_bytes());
        buf.extend_from_slice(&(dk as u64).to_le_bytes());
        buf.extend_from_slice(&(dv as u64).to_le_bytes());
        buf.extend_from_slice(&(cdim as u64).to_le_bytes());
        buf.extend_from_slice(&(ksz as u64).to_le_bytes());
    }
    sha256_hex(&buf)
}

pub(crate) fn estimate_manifest_bytes(m: &MemoryPageManifest) -> usize {
    let opt_str_cap = |s: &Option<String>| s.as_ref().map_or(0, String::capacity);
    let mut total = std::mem::size_of::<MemoryPageManifest>()
        .saturating_add(m.content_hash.capacity())
        .saturating_add(m.tokenizer_fingerprint.capacity())
        .saturating_add(m.embedder_fingerprint.capacity())
        .saturating_add(m.representation_kind.capacity())
        .saturating_add(m.model_fingerprint.capacity())
        .saturating_add(opt_str_cap(&m.adapter_fingerprint))
        .saturating_add(m.dtype.capacity())
        .saturating_add(m.quantization.capacity())
        .saturating_add(m.position_contract.capacity())
        .saturating_add(m.payload_reference.capacity())
        .saturating_add(m.checksum.capacity())
        .saturating_add(opt_str_cap(&m.manifest_hmac_hex))
        .saturating_add(opt_str_cap(&m.prefix_token_sha256))
        .saturating_add(opt_str_cap(&m.separator))
        .saturating_add(opt_str_cap(&m.family))
        .saturating_add(opt_str_cap(&m.question_sha256))
        .saturating_add(opt_str_cap(&m.system_prompt_sha256))
        .saturating_add(opt_str_cap(&m.rank0_chunk_id))
        .saturating_add(m.source_byte_ranges.capacity() * std::mem::size_of::<(usize, usize)>())
        .saturating_add(m.token_ids.capacity() * std::mem::size_of::<u32>())
        .saturating_add(m.byte_token_map.capacity() * std::mem::size_of::<(usize, usize)>())
        .saturating_add(m.layer_set.capacity() * std::mem::size_of::<u16>())
        .saturating_add(m.shape.capacity() * std::mem::size_of::<usize>())
        .saturating_add(
            m.ordered_revisions.capacity() * std::mem::size_of::<mongrelkv::OrderedRevision>(),
        )
        .saturating_add(
            m.chunk_spans.capacity()
                * std::mem::size_of::<mongrelkv::security::MongrelKvChunkSpan>(),
        )
        .saturating_add(m.constituent_memory_ids.capacity() * std::mem::size_of::<i64>());
    for rev in &m.ordered_revisions {
        total = total.saturating_add(rev.content_hash.capacity());
    }
    for span in &m.chunk_spans {
        total = total.saturating_add(span.id.capacity());
    }
    if let Some(ref bfp) = m.base_fingerprint {
        total = total
            .saturating_add(opt_str_cap(&bfp.schema))
            .saturating_add(opt_str_cap(&bfp.base_model_name_or_path))
            .saturating_add(opt_str_cap(&bfp.vo_basis_sha256))
            .saturating_add(opt_str_cap(&bfp.rotation_kind))
            .saturating_add(opt_str_cap(&bfp.rotation_sha256))
            .saturating_add(
                bfp.rotation_layers
                    .as_ref()
                    .map_or(0, |v| v.capacity() * std::mem::size_of::<u32>()),
            );
    }
    total
}

fn estimate_digest_key_bytes(key: &VerificationDigestKey) -> usize {
    std::mem::size_of::<VerificationDigestKey>()
        .saturating_add(key.page_sha256.capacity())
        .saturating_add(key.manifest_sha256.as_ref().map_or(0, String::capacity))
        .saturating_add(key.raw_sha256.as_ref().map_or(0, String::capacity))
        .saturating_add(key.policy_static_digest.capacity())
}

fn estimate_path_meta_entry_bytes(key: &PathMetaKey, entry: &PathMetaCacheEntry) -> usize {
    std::mem::size_of::<PathMetaKey>()
        .saturating_add(std::mem::size_of::<PathMetaCacheEntry>())
        .saturating_add(key.allowed_dirs_digest.capacity())
        .saturating_add(key.tenant_id.capacity())
        .saturating_add(key.page_path.capacity())
        .saturating_add(key.policy_static_digest.capacity())
        .saturating_add(entry.rel_page_path.capacity())
        .saturating_add(entry.resolved_path.capacity())
        .saturating_add(entry.canonical_path.as_ref().map_or(0, String::capacity))
        .saturating_add(estimate_digest_key_bytes(&entry.digest_key))
        .saturating_add(entry.page_sha256.capacity())
        .saturating_add(entry.manifest.as_ref().map_or(0, estimate_manifest_bytes))
}

pub(crate) fn estimate_digest_entry_bytes(
    key: &VerificationDigestKey,
    entry: &VerifiedDigestCacheEntry,
) -> usize {
    std::mem::size_of::<VerifiedDigestCacheEntry>()
        .saturating_add(estimate_digest_key_bytes(key))
        .saturating_add(entry.page_sha256.capacity())
        .saturating_add(entry.manifest.as_ref().map_or(0, estimate_manifest_bytes))
        .saturating_add(estimate_payload_bytes(&entry.payload))
}

pub(crate) fn estimate_payload_bytes(payload: &MongrelPayload) -> usize {
    match payload {
        MongrelPayload::Mkkv(page) => {
            let mut total = std::mem::size_of::<mongrelkv::MkkvPage>().saturating_add(
                page.layers.capacity() * std::mem::size_of::<mongrelkv::MkkvLayer>(),
            );
            for l in &page.layers {
                total = total
                    .saturating_add(l.k_data.capacity())
                    .saturating_add(l.v_data.capacity())
                    .saturating_add(l.k_scales_f16.capacity())
                    .saturating_add(l.v_scales_f16.capacity());
            }
            total
        }
        MongrelPayload::Mhsp(page) => {
            let mut total = std::mem::size_of::<mongrelkv::Qwen4StatePage>()
                .saturating_add(page.tok_hist.capacity() * std::mem::size_of::<i32>())
                .saturating_add(page.ple_conv.capacity() * std::mem::size_of::<f32>())
                .saturating_add(page.last_h_nextn.capacity() * std::mem::size_of::<f32>())
                .saturating_add(
                    page.layers.capacity() * std::mem::size_of::<mongrelkv::Qwen4LayerState>(),
                );
            for l in &page.layers {
                if let Some(ref k) = l.k_bytes {
                    total = total.saturating_add(k.capacity());
                }
                if let Some(ref v) = l.v_bytes {
                    total = total.saturating_add(v.capacity());
                }
                if let Some(ref gdn) = l.gdn {
                    if let Some(ref c) = gdn.conv_state {
                        total = total.saturating_add(c.capacity() * std::mem::size_of::<f32>());
                    }
                    if let Some(ref s) = gdn.state {
                        total = total.saturating_add(s.capacity() * std::mem::size_of::<f32>());
                    }
                }
                if let Some(ref idx) = l.indexer {
                    total = total
                        .saturating_add(idx.ring.capacity() * std::mem::size_of::<f32>())
                        .saturating_add(idx.pooled_keys.capacity() * std::mem::size_of::<f32>());
                }
            }
            total
        }
        MongrelPayload::Chsp(page) => {
            let mut total = std::mem::size_of::<mongrelkv::CascadeStatePage>()
                .saturating_add(page.header.position_contract.capacity())
                .saturating_add(page.header.layer_pattern.capacity())
                .saturating_add(page.last_hidden.capacity() * std::mem::size_of::<f32>())
                .saturating_add(
                    page.mamba_layers.capacity()
                        * std::mem::size_of::<mongrelkv::CascadeMambaLayer>(),
                )
                .saturating_add(
                    page.attn_layers.capacity()
                        * std::mem::size_of::<mongrelkv::CascadeAttnLayer>(),
                );
            for l in &page.mamba_layers {
                total = total
                    .saturating_add(l.conv_state.capacity() * std::mem::size_of::<f32>())
                    .saturating_add(l.ssm_state.capacity() * std::mem::size_of::<f32>());
            }
            for l in &page.attn_layers {
                total = total
                    .saturating_add(l.k_bytes.capacity())
                    .saturating_add(l.v_bytes.capacity());
            }
            total
        }
    }
}

pub(crate) struct ValidatedCachedRequest {
    pub(crate) pos_offset: u32,
    pub(crate) captured_origin: u32,
    pub(crate) isolation_salt: String,
    pub(crate) rope_base: Option<f64>,
    pub(crate) rope_dim: Option<u32>,
    pub(crate) rope_style: Option<RopeStyle>,
}

fn eq_hex_ct(a: &str, b: &str) -> bool {
    let a = a.trim().to_ascii_lowercase();
    let b = b.trim().to_ascii_lowercase();
    constant_time_eq(a.as_bytes(), b.as_bytes())
}

pub(crate) struct ResolvedRequestProvenance {
    pub(crate) bound_sys: Option<String>,
    pub(crate) captured_origin: u32,
    pub(crate) eff_sys: Option<String>,
    pub(crate) eff_bfp: Option<String>,
}

/// Shared request-provenance resolver used by BOTH `verify_bytes` (cold path) and
/// `validate_cached_meta_for_request` (warm stat-verified path) so cold and warm paths
/// enforce identical `base_fingerprint`, `system_prompt`, `captured_origin`, and
/// `isolation_salt` derivation semantics.
pub(crate) fn resolve_request_provenance(
    req: &MongrelRequest,
    policy: &PageSecurityPolicy,
    manifest: Option<&MemoryPageManifest>,
) -> Result<ResolvedRequestProvenance, MongrelError> {
    if let Some(ref bfp) = req.base_fingerprint {
        parse_hex_32(bfp, "request base_fingerprint")?;
        if manifest
            .and_then(|m| m.base_fingerprint.as_ref()?.vo_basis_sha256.as_ref())
            .is_none()
        {
            return Err(MongrelError::Security(
                "base_fingerprint pin requires manifest with vo_basis_sha256".into(),
            ));
        }
    }
    if req.system_prompt_sha256.is_some()
        && manifest
            .and_then(|m| m.system_prompt_sha256.as_ref())
            .is_none()
    {
        return Err(MongrelError::Security(
            "system_prompt_sha256 pin requires manifest with system_prompt_sha256".into(),
        ));
    }

    let bound_sys: Option<String> = match (&req.system_prompt, &req.system_prompt_sha256) {
        (Some(text), Some(asked)) => {
            parse_hex_32(asked, "request system_prompt_sha256")?;
            let actual = sha256_hex(text.as_bytes());
            if !eq_hex_ct(asked, &actual) {
                return Err(MongrelError::Security(
                    "request system_prompt_sha256 disagrees with actual system_prompt".into(),
                ));
            }
            Some(actual)
        }
        (Some(text), None) => Some(sha256_hex(text.as_bytes())),
        (None, Some(asked)) => {
            parse_hex_32(asked, "request system_prompt_sha256")?;
            Some(asked.trim().to_ascii_lowercase())
        }
        (None, None) => None,
    };

    if manifest
        .and_then(|m| m.system_prompt_sha256.as_ref())
        .is_some()
        && bound_sys.is_none()
    {
        return Err(MongrelError::Security(
            "page manifest requires system_prompt_sha256 binding".into(),
        ));
    }

    let man_origin = manifest.and_then(|m| m.captured_token_origin);
    if let (Some(r), Some(m)) = (req.captured_origin, man_origin) {
        if r != m {
            return Err(MongrelError::Security(format!(
                "request captured_token_origin ({r}) disagrees with manifest ({m})"
            )));
        }
    }
    let captured_origin = req.captured_origin.or(man_origin).unwrap_or(0);

    let eff_sys = bound_sys
        .as_deref()
        .or_else(|| manifest.and_then(|m| m.system_prompt_sha256.as_deref()))
        .or(policy.expected_system_prompt_sha256.as_deref())
        .map(str::to_owned);
    let eff_bfp = req
        .base_fingerprint
        .as_deref()
        .or_else(|| manifest.and_then(|m| m.base_fingerprint.as_ref()?.vo_basis_sha256.as_deref()))
        .or(policy.expected_base_fingerprint.as_deref())
        .map(str::to_owned);

    Ok(ResolvedRequestProvenance {
        bound_sys,
        captured_origin,
        eff_sys,
        eff_bfp,
    })
}

/// Shared fail-closed per-request security enforcement and isolation-salt derivation for
/// lightweight stat-verified path-metadata hits and verified-page digest cache hits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_cached_meta_for_request(
    cfg: &MongrelConfig,
    req: &MongrelRequest,
    policy: &PageSecurityPolicy,
    format: PageFormat,
    page_sha256: &str,
    page_crc32: u32,
    manifest: Option<&MemoryPageManifest>,
    raw_sidecar_verified: bool,
) -> Result<ValidatedCachedRequest, MongrelError> {
    if let Some(exp_crc) = policy.expected_crc32 {
        if page_crc32 != exp_crc {
            return Err(MongrelError::Security(format!(
                "page CRC32 mismatch: actual 0x{page_crc32:08x} != expected 0x{exp_crc:08x}"
            )));
        }
    }
    if let Some(ref exp_sha) = policy.expected_sha256 {
        parse_hex_32(exp_sha, "expected_sha256")?;
        if !eq_hex_ct(page_sha256, exp_sha) {
            return Err(MongrelError::Security(
                "page SHA-256 digest mismatch".into(),
            ));
        }
    }

    let prov = resolve_request_provenance(req, policy, manifest)?;
    let bound_sys = prov.bound_sys;
    let captured_origin = prov.captured_origin;

    if policy.require_manifest && manifest.is_none() {
        return Err(MongrelError::Security(
            "page manifest is required by security policy but absent".into(),
        ));
    }

    if let Some(m) = manifest {
        if m.enable_thinking == Some(true) {
            return Err(MongrelError::Security(
                "manifest enable_thinking=true is forbidden (fail-closed)".into(),
            ));
        }
        if let Some(ref bfp) = m.base_fingerprint {
            bfp.validate(false)?;
        }
        if let Some(ref key) = policy.manifest_hmac_key {
            m.verify_hmac(key)?;
        }
        let require_binding = policy.require_checksum || policy.manifest_hmac_key.is_some();
        if require_binding {
            if m.checksum.is_empty() || m.content_hash.is_empty() {
                return Err(MongrelError::Security(
                    "authenticated / checksum-required manifest must bind non-empty content_hash and checksum to the page"
                        .into(),
                ));
            }
            parse_hex_32(&m.content_hash, "manifest.content_hash")?;
            parse_hex_32(&m.checksum, "manifest.checksum")?;
        }
        if (!m.content_hash.is_empty() || !m.checksum.is_empty()) && !raw_sidecar_verified {
            return Err(MongrelError::Security(
                "manifest declares content_hash/checksum but .raw sidecar was not verified".into(),
            ));
        }
        if let Some(exp_scope) = policy.expected_principal_scope {
            if m.principal_scope != exp_scope {
                return Err(MongrelError::Security(format!(
                    "manifest principal_scope {:?} does not match authorized scope {exp_scope:?}",
                    m.principal_scope
                )));
            }
        }
        if let Some(min_pol) = policy.min_policy_generation {
            if m.policy_generation < min_pol {
                return Err(MongrelError::Security(format!(
                    "manifest policy_generation {} < required {min_pol}",
                    m.policy_generation
                )));
            }
        }
        if let Some(min_tx) = policy.min_transaction_generation {
            if m.transaction_generation < min_tx {
                return Err(MongrelError::Security(format!(
                    "manifest transaction_generation {} < required {min_tx}",
                    m.transaction_generation
                )));
            }
        }
        let check_ts = match policy.current_unix_ts {
            Some(ts) => ts,
            None => {
                let now_u64 = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_err(|e| {
                        MongrelError::Security(format!("system clock precedes UNIX_EPOCH: {e}"))
                    })?
                    .as_secs();
                i64::try_from(now_u64).map_err(|_| {
                    MongrelError::Security("system clock timestamp overflows i64".into())
                })?
            }
        };
        if check_ts < m.valid_from_ts || (m.valid_to_ts > 0 && check_ts > m.valid_to_ts) {
            return Err(MongrelError::Security(format!(
                "manifest validity window [{}, {}] excludes timestamp {check_ts}",
                m.valid_from_ts, m.valid_to_ts
            )));
        }
    } else if policy.manifest_hmac_key.is_some()
        || policy.require_checksum
        || policy.expected_principal_scope.is_some()
        || policy.min_policy_generation.is_some()
        || policy.min_transaction_generation.is_some()
        || policy.current_unix_ts.is_some()
    {
        return Err(MongrelError::Security(
            "manifest required for HMAC / checksum / authorization verification but absent".into(),
        ));
    }

    let need_sys =
        policy.require_system_prompt_sha256 || policy.expected_system_prompt_sha256.is_some();
    let manifest_sys = manifest.and_then(|m| m.system_prompt_sha256.as_deref());
    if let Some(m_sys) = manifest_sys {
        parse_hex_32(m_sys, "manifest.system_prompt_sha256")?;
    }
    if need_sys {
        let Some(m_sys) = manifest_sys else {
            return Err(MongrelError::Security(
                "system_prompt_sha256 verification requires page manifest provenance".into(),
            ));
        };
        if let Some(ref exp) = policy.expected_system_prompt_sha256 {
            parse_hex_32(exp, "expected_system_prompt_sha256")?;
            if !eq_hex_ct(m_sys, exp) {
                return Err(MongrelError::Security(
                    "manifest system_prompt_sha256 does not match policy".into(),
                ));
            }
        }
        if let Some(ref req_sys) = bound_sys {
            if !eq_hex_ct(req_sys, m_sys) {
                return Err(MongrelError::Security(
                    "request system_prompt_sha256 does not match manifest".into(),
                ));
            }
        }
    } else if let (Some(ref req_sys), Some(m_sys)) = (&bound_sys, manifest_sys) {
        if !eq_hex_ct(req_sys, m_sys) {
            return Err(MongrelError::Security(
                "request system_prompt_sha256 does not match manifest".into(),
            ));
        }
    }

    let need_bfp = policy.require_base_fingerprint
        || policy.expected_base_fingerprint.is_some()
        || policy.expected_is_oscar_rv_folded.is_some();
    let manifest_bfp = manifest.and_then(|m| m.base_fingerprint.as_ref());
    if let Some(ref req_bfp) = req.base_fingerprint {
        parse_hex_32(req_bfp, "request base_fingerprint")?;
        let Some(vo) = manifest_bfp.and_then(|b| b.vo_basis_sha256.as_deref()) else {
            return Err(MongrelError::Security(
                "base_fingerprint pin requires manifest with vo_basis_sha256".into(),
            ));
        };
        parse_hex_32(vo, "manifest.base_fingerprint.vo_basis_sha256")?;
        if !eq_hex_ct(req_bfp, vo) {
            return Err(MongrelError::Security(
                "request base_fingerprint does not match manifest vo_basis_sha256".into(),
            ));
        }
    }
    if need_bfp {
        let Some(bfp) = manifest_bfp else {
            return Err(MongrelError::Security(
                "base_fingerprint verification requires page manifest provenance".into(),
            ));
        };
        if policy.require_base_fingerprint || policy.expected_base_fingerprint.is_some() {
            let Some(ref vo) = bfp.vo_basis_sha256 else {
                return Err(MongrelError::Security(
                    "page manifest base_fingerprint missing vo_basis_sha256".into(),
                ));
            };
            parse_hex_32(vo, "manifest.base_fingerprint.vo_basis_sha256")?;
            if let Some(ref exp) = policy.expected_base_fingerprint {
                parse_hex_32(exp, "expected_base_fingerprint")?;
                if !eq_hex_ct(vo, exp) {
                    return Err(MongrelError::Security(
                        "manifest vo_basis_sha256 does not match policy base_fingerprint".into(),
                    ));
                }
            }
        }
        if let Some(exp_folded) = policy.expected_is_oscar_rv_folded {
            if bfp.is_oscar_rv_folded != Some(exp_folded) {
                return Err(MongrelError::Security(format!(
                    "manifest is_oscar_rv_folded ({:?}) != expected Some({exp_folded})",
                    bfp.is_oscar_rv_folded
                )));
            }
        }
    }

    let effective_pos_offset = match format {
        PageFormat::Mkkv => req.pos_offset,
        PageFormat::Mhsp => {
            if req.pos_offset != 0 || captured_origin != 0 {
                return Err(MongrelError::Security(
                    "MHSP requires pos_offset == 0 and captured_token_origin == 0".into(),
                ));
            }
            0
        }
        PageFormat::Chsp => {
            if req.pos_offset != 0 || captured_origin != 0 {
                return Err(MongrelError::Security(
                    "CHSP requires pos_offset == 0 and captured_token_origin == 0".into(),
                ));
            }
            0
        }
    };

    let tenant = req.tenant_id.as_deref().unwrap_or("");
    let isolation_salt = try_compute_prefix_cache_isolation_salt(
        tenant,
        &[page_sha256],
        prov.eff_sys.as_deref(),
        prov.eff_bfp.as_deref(),
        effective_pos_offset,
    )?;

    Ok(ValidatedCachedRequest {
        pos_offset: effective_pos_offset,
        captured_origin,
        isolation_salt,
        rope_base: req.rope_base.or(cfg.rope_base),
        rope_dim: req.rope_dim.or(cfg.rope_dim),
        rope_style: req.rope_style.or(cfg.rope_style),
    })
}

pub(crate) fn materialize_verified_page_from_digest(
    entry: &VerifiedDigestCacheEntry,
    validated: ValidatedCachedRequest,
) -> VerifiedMongrelPage {
    VerifiedMongrelPage {
        format: entry.format,
        page_sha256: entry.page_sha256.clone(),
        isolation_salt: validated.isolation_salt,
        pos_offset: validated.pos_offset,
        captured_origin: validated.captured_origin,
        n_tokens: entry.n_tokens,
        rope_base: validated.rope_base,
        rope_dim: validated.rope_dim,
        rope_style: validated.rope_style,
        manifest: entry.manifest.clone(),
        payload: (*entry.payload).clone(),
    }
}

/// Confined, descriptor-pinned stat snapshot captured via `openat(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`
/// and `fstat(fd)` before reading any bytes from disk. Retains the open descriptors across
/// warm-hit validation so unlinked inodes cannot be reused before the closing re-stat check.
pub(crate) struct StattedConfinedBundle {
    pub(crate) allowed_root: PathBuf,
    pub(crate) rel_page_path: PathBuf,
    pub(crate) resolved_path: String,
    pub(crate) canonical_path: Option<String>,
    pub(crate) page_leaf: String,
    pub(crate) bundle_id: BundleStatIdentity,
    #[cfg(unix)]
    held_fds: (fs::File, Option<fs::File>, Option<fs::File>),
}

/// Loaded bytes read atomically via single-`parent_fd` `read_confined_page_bundle`
/// (`SECURITY.md` §4), paired with pre/post `fstat(fd)` stability verification so
/// concurrently mutated or coarse-clock racy files can never poison `path_meta`.
pub(crate) struct ReadConfinedBundle {
    pub(crate) page_bytes: Vec<u8>,
    pub(crate) manifest_bytes: Option<Vec<u8>>,
    pub(crate) raw_bytes: Option<Vec<u8>>,
    pub(crate) rel_page_path: Option<String>,
    pub(crate) resolved_path: Option<String>,
    pub(crate) canonical_path: Option<String>,
    pub(crate) stable_bundle_id: Option<BundleStatIdentity>,
}

fn validate_confined_path_str(raw_path: &Path) -> Result<&str, MongrelError> {
    let path_str = raw_path
        .to_str()
        .ok_or_else(|| MongrelError::Security("path is not valid UTF-8".into()))?;
    if path_str.is_empty()
        || path_str.contains('\0')
        || path_str.contains('\\')
        || path_str.starts_with('~')
        || path_str.ends_with('/')
    {
        return Err(MongrelError::Security(format!(
            "invalid confined path '{path_str}'"
        )));
    }
    Ok(path_str)
}

fn validate_relative_components<'a>(
    rel_str: &'a str,
    label: &str,
) -> Result<Vec<&'a str>, MongrelError> {
    if rel_str.is_empty()
        || rel_str.contains('\0')
        || rel_str.contains('\\')
        || rel_str.starts_with('~')
        || rel_str.starts_with('/')
        || rel_str.ends_with('/')
    {
        return Err(MongrelError::Security(format!(
            "invalid confined relative path '{label}'"
        )));
    }
    let mut parts = Vec::new();
    for seg in rel_str.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(MongrelError::Security(format!(
                "disallowed path segment '{seg}' in '{label}'"
            )));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Err(MongrelError::Security(format!(
            "confined path '{label}' has no filename"
        )));
    }
    Ok(parts)
}

fn is_confined_not_found(err: &mongrelkv::Error, rel_str: &str) -> bool {
    match err {
        mongrelkv::Error::Security(msg) => {
            *msg == format!("path '{rel_str}' not found inside allowed_dirs")
        }
        _ => false,
    }
}

fn join_rel_sibling(rel_parent: &str, filename: &str) -> String {
    if rel_parent.is_empty() {
        filename.to_string()
    } else {
        format!("{rel_parent}/{filename}")
    }
}

#[cfg(unix)]
fn stat_open_file(
    file: &fs::File,
    max_bytes: usize,
    label: &str,
) -> Result<FileStatIdentity, MongrelError> {
    use std::os::unix::fs::MetadataExt;

    let meta = file
        .metadata()
        .map_err(|e| MongrelError::Security(format!("fstat failed on '{label}': {e}")))?;
    if !meta.file_type().is_file() {
        return Err(MongrelError::Security(format!(
            "confined leaf '{label}' is not a regular file"
        )));
    }
    let size = meta.size();
    if size > max_bytes as u64 {
        return Err(MongrelError::Security(format!(
            "file '{label}' size {size} exceeds max_bytes={max_bytes}"
        )));
    }
    Ok(FileStatIdentity {
        dev: meta.dev(),
        ino: meta.ino(),
        size,
        mtime_sec: meta.mtime(),
        mtime_nsec: meta.mtime_nsec(),
        ctime_sec: meta.ctime(),
        ctime_nsec: meta.ctime_nsec(),
    })
}

#[cfg(unix)]
fn try_open_and_stat_sidecar(
    rel_sidecar: &str,
    allowed_root: &PathBuf,
    max_bytes: usize,
) -> Result<Option<(fs::File, FileStatIdentity, String)>, MongrelError> {
    match open_confined_regular_file(Path::new(rel_sidecar), std::slice::from_ref(allowed_root)) {
        Ok(file) => {
            let id = stat_open_file(&file, max_bytes, rel_sidecar)?;
            Ok(Some((file, id, rel_sidecar.to_string())))
        }
        Err(err) if is_confined_not_found(&err, rel_sidecar) => Ok(None),
        Err(err) => Err(MongrelError::from(err)),
    }
}

#[cfg(unix)]
fn stat_confined_parent_dir(
    allowed_root: &Path,
    parent_parts: &[String],
) -> Result<(u64, u64), MongrelError> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    let mut cur_path = allowed_root.to_path_buf();
    let root_file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(&cur_path)
        .map_err(|e| {
            MongrelError::Security(format!(
                "confined parent open failed at root '{}': {e}",
                cur_path.display()
            ))
        })?;
    let mut last_meta = root_file
        .metadata()
        .map_err(|e| MongrelError::Security(format!("fstat failed on allowed_root: {e}")))?;
    if !last_meta.is_dir() {
        return Err(MongrelError::Security(
            "allowed_dir is not a directory".into(),
        ));
    }
    for part in parent_parts {
        cur_path.push(part);
        let dir_file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&cur_path)
            .map_err(|e| {
                MongrelError::Security(format!(
                    "confined parent traversal failed at component '{part}': {e}"
                ))
            })?;
        last_meta = dir_file.metadata().map_err(|e| {
            MongrelError::Security(format!("fstat failed at component '{part}': {e}"))
        })?;
        if !last_meta.is_dir() {
            return Err(MongrelError::Security(format!(
                "confined parent component '{part}' is not a directory"
            )));
        }
    }
    Ok((last_meta.dev(), last_meta.ino()))
}

#[cfg(unix)]
fn is_stat_safe_to_cache(id: &FileStatIdentity, now_sec: i64) -> bool {
    // Reject caching if ctime/mtime are in the future (clock skew) or if the filesystem reports
    // zero sub-second resolution and the file was touched within the current/previous second
    // (classic racy-stat window on 1-second-granularity filesystems).
    if id.ctime_sec > now_sec.saturating_add(1) || id.mtime_sec > now_sec.saturating_add(1) {
        return false;
    }
    if id.ctime_nsec == 0 && id.mtime_nsec == 0 {
        let newest = id.ctime_sec.max(id.mtime_sec);
        if now_sec.saturating_sub(newest) <= 1 {
            return false;
        }
    }
    true
}

#[cfg(unix)]
fn bundle_safe_to_cache(bundle: &BundleStatIdentity) -> bool {
    let Ok(now_u64) = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
    else {
        return false;
    };
    let Ok(now_sec) = i64::try_from(now_u64) else {
        return false;
    };
    is_stat_safe_to_cache(&bundle.page, now_sec)
        && bundle
            .manifest
            .as_ref()
            .is_none_or(|m| is_stat_safe_to_cache(m, now_sec))
        && bundle
            .raw
            .as_ref()
            .is_none_or(|r| is_stat_safe_to_cache(r, now_sec))
}

/// Opens the confined page file and its optional sibling `.raw` and `.manifest.json`
/// sidecars via `openat(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`, verifies parent directory
/// `(dev, ino)` consistency before and after opening the bundle (failing closed on parent swap),
/// and captures their `fstat(fd)` identities without reading a single byte of file payload.
pub(crate) fn open_and_stat_confined_bundle(
    page_path: &Path,
    allowed_dirs: &[PathBuf],
    max_page_bytes: usize,
) -> Result<StattedConfinedBundle, MongrelError> {
    if allowed_dirs.is_empty() {
        return Err(MongrelError::Disabled);
    }
    let path_str = validate_confined_path_str(page_path)?;

    #[cfg(unix)]
    {
        let mut opened: Option<(PathBuf, String, Vec<String>, fs::File)> = None;
        if page_path.is_absolute() {
            'outer: for allowed in allowed_dirs {
                let mut candidates = vec![allowed.clone()];
                if let Ok(canon) = fs::canonicalize(allowed) {
                    if canon != *allowed {
                        candidates.push(canon);
                    }
                }
                for root in &candidates {
                    if let Ok(rel) = page_path.strip_prefix(root) {
                        let rel_s = rel.to_str().ok_or_else(|| {
                            MongrelError::Security("relative path is not valid UTF-8".into())
                        })?;
                        let parts = validate_relative_components(rel_s, path_str)?;
                        match open_confined_regular_file(
                            Path::new(rel_s),
                            std::slice::from_ref(allowed),
                        ) {
                            Ok(file) => {
                                opened = Some((
                                    allowed.clone(),
                                    rel_s.to_string(),
                                    parts.into_iter().map(str::to_string).collect(),
                                    file,
                                ));
                                break 'outer;
                            }
                            Err(err) if is_confined_not_found(&err, rel_s) => {}
                            Err(err) => return Err(MongrelError::from(err)),
                        }
                    }
                }
            }
            if opened.is_none() {
                return Err(MongrelError::Security(format!(
                    "path '{path_str}' escapes or is not found inside allowed_dirs"
                )));
            }
        } else {
            let parts = validate_relative_components(path_str, path_str)?;
            for allowed in allowed_dirs {
                match open_confined_regular_file(Path::new(path_str), std::slice::from_ref(allowed))
                {
                    Ok(file) => {
                        opened = Some((
                            allowed.clone(),
                            path_str.to_string(),
                            parts.iter().map(|s| (*s).to_string()).collect(),
                            file,
                        ));
                        break;
                    }
                    Err(err) if is_confined_not_found(&err, path_str) => {}
                    Err(err) => return Err(MongrelError::from(err)),
                }
            }
            if opened.is_none() {
                return Err(MongrelError::Security(format!(
                    "path '{path_str}' not found inside allowed_dirs"
                )));
            }
        }

        let (allowed_root, rel_page_str, parts, page_file) = opened.expect("checked above");
        let leaf = parts.last().cloned().expect("parts is non-empty");
        let parent_parts = &parts[..parts.len() - 1];
        let rel_parent = parent_parts.join("/");
        let (parent_dev, parent_ino) = stat_confined_parent_dir(&allowed_root, parent_parts)?;
        let page_id = stat_open_file(&page_file, max_page_bytes, &leaf)?;

        let stem = Path::new(&leaf)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&leaf);

        let raw_rel = join_rel_sibling(&rel_parent, &format!("{stem}.raw"));
        let (raw_file, raw_id) =
            match try_open_and_stat_sidecar(&raw_rel, &allowed_root, max_page_bytes)? {
                Some((file, id, _label)) => (Some(file), Some(id)),
                None => (None, None),
            };

        let primary_man_name = format!("{stem}.manifest.json");
        let fallback_man_name = format!("{leaf}.manifest.json");
        let primary_man_rel = join_rel_sibling(&rel_parent, &primary_man_name);
        let (manifest_file, manifest_id) =
            match try_open_and_stat_sidecar(&primary_man_rel, &allowed_root, MAX_MANIFEST_BYTES)? {
                Some((file, id, _label)) => (Some(file), Some(id)),
                None if fallback_man_name != primary_man_name => {
                    let fallback_man_rel = join_rel_sibling(&rel_parent, &fallback_man_name);
                    match try_open_and_stat_sidecar(
                        &fallback_man_rel,
                        &allowed_root,
                        MAX_MANIFEST_BYTES,
                    )? {
                        Some((file, id, _label)) => (Some(file), Some(id)),
                        None => (None, None),
                    }
                }
                None => (None, None),
            };

        // Fail closed if the parent directory was renamed/swapped or the page leaf changed
        // between opening the page and opening its sibling sidecars.
        let (parent_dev_post, parent_ino_post) =
            stat_confined_parent_dir(&allowed_root, parent_parts)?;
        if parent_dev_post != parent_dev || parent_ino_post != parent_ino {
            return Err(MongrelError::Security(format!(
                "confined parent directory changed while opening bundle for '{leaf}' (TOCTOU)"
            )));
        }
        let recheck_page_file = open_confined_regular_file(
            Path::new(&rel_page_str),
            std::slice::from_ref(&allowed_root),
        )?;
        let recheck_page_id = stat_open_file(&recheck_page_file, max_page_bytes, &leaf)?;
        if recheck_page_id != page_id {
            return Err(MongrelError::Security(format!(
                "confined page '{leaf}' changed while opening sibling sidecars (TOCTOU)"
            )));
        }

        let resolved_pb = allowed_root.join(&rel_page_str);
        let resolved_path = resolved_pb.to_string_lossy().into_owned();
        let canonical_path = fs::canonicalize(&resolved_pb)
            .ok()
            .map(|p| p.to_string_lossy().into_owned());

        Ok(StattedConfinedBundle {
            allowed_root,
            rel_page_path: PathBuf::from(rel_page_str),
            resolved_path,
            canonical_path,
            page_leaf: leaf,
            bundle_id: BundleStatIdentity {
                parent_dev,
                parent_ino,
                page: page_id,
                manifest: manifest_id,
                raw: raw_id,
            },
            held_fds: (page_file, manifest_file, raw_file),
        })
    }
    #[cfg(not(unix))]
    {
        let _ = (path_str, max_page_bytes);
        Err(MongrelError::Security(
            "descriptor-pinned O_NOFOLLOW confinement requires a POSIX platform".into(),
        ))
    }
}

/// Closing stat re-verification executed immediately before returning or committing a
/// warm stat-verified cache hit: verifies both `fstat(fd)` on the retained open descriptors
/// (defending against in-place mutation and inode reuse) and a fresh confined re-stat of
/// the bundle path (defending against path/sidecar/parent swaps).
pub(crate) fn verify_statted_bundle_unchanged(
    statted: &StattedConfinedBundle,
    max_page_bytes: usize,
) -> Result<bool, MongrelError> {
    #[cfg(unix)]
    {
        let (ref page_f, ref man_f, ref raw_f) = statted.held_fds;
        if stat_open_file(page_f, max_page_bytes, &statted.page_leaf)? != statted.bundle_id.page {
            return Ok(false);
        }
        if let (Some(f), Some(expected)) = (man_f, statted.bundle_id.manifest) {
            if stat_open_file(f, MAX_MANIFEST_BYTES, "manifest")? != expected {
                return Ok(false);
            }
        }
        if let (Some(f), Some(expected)) = (raw_f, statted.bundle_id.raw) {
            if stat_open_file(f, max_page_bytes, "raw")? != expected {
                return Ok(false);
            }
        }
    }
    let closing = open_and_stat_confined_bundle(
        &statted.rel_page_path,
        std::slice::from_ref(&statted.allowed_root),
        max_page_bytes,
    )?;
    Ok(closing.bundle_id == statted.bundle_id)
}

#[cfg(unix)]
fn read_open_file_verified(
    file: &mut fs::File,
    expected_id: &FileStatIdentity,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, MongrelError> {
    if expected_id.size > max_bytes as u64 {
        return Err(MongrelError::Security(format!(
            "file '{label}' size {} exceeds max_bytes={max_bytes}",
            expected_id.size
        )));
    }
    let pre_id = stat_open_file(file, max_bytes, label)?;
    if pre_id != *expected_id {
        return Err(MongrelError::Security(format!(
            "confined file '{label}' changed before read (TOCTOU)"
        )));
    }
    let cap = usize::try_from(expected_id.size)
        .unwrap_or(max_bytes)
        .min(max_bytes);
    let mut buf = Vec::with_capacity(cap);
    let limit = (max_bytes as u64).saturating_add(1);
    file.by_ref()
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| MongrelError::Security(format!("I/O error reading '{label}': {e}")))?;
    if buf.len() > max_bytes {
        return Err(MongrelError::Security(format!(
            "file '{label}' exceeded max_bytes={max_bytes} while reading"
        )));
    }
    let post_id = stat_open_file(file, max_bytes, label)?;
    if post_id != *expected_id || (buf.len() as u64) != expected_id.size {
        return Err(MongrelError::Security(format!(
            "confined file '{label}' changed concurrently during read (TOCTOU)"
        )));
    }
    Ok(buf)
}

/// Reads the confined page bundle without any path-reopen TOCTOU gap.
///
/// When `pre_stat` is supplied (default stat-verified mode on POSIX), bytes are read directly
/// from the already-open confined descriptors retained in `pre_stat.held_fds`, with pre-read
/// and post-read `fstat(fd)` verification on every descriptor plus a closing confined path
/// re-stat (`verify_statted_bundle_unchanged`) before advertising `stable_bundle_id`. This
/// prevents swap-and-restore cache poisoning (where an attacker swaps A -> B -> A between
/// stat and path re-open) because bytes are never read from any descriptor other than the
/// verified `pre_stat` inodes.
///
/// When `pre_stat` is `None` (`strict_disk_reverify` or non-POSIX), reads directly via
/// `mongrelkv::security::read_confined_page_bundle` and returns `stable_bundle_id: None`.
pub(crate) fn read_confined_bundle_atomic(
    page_path: &Path,
    allowed_dirs: &[PathBuf],
    max_page_bytes: usize,
    pre_stat: Option<StattedConfinedBundle>,
) -> Result<ReadConfinedBundle, MongrelError> {
    #[cfg(unix)]
    if let Some(mut st) = pre_stat {
        let page_bytes = read_open_file_verified(
            &mut st.held_fds.0,
            &st.bundle_id.page,
            max_page_bytes,
            &st.page_leaf,
        )?;
        let manifest_bytes = match (&mut st.held_fds.1, &st.bundle_id.manifest) {
            (Some(f), Some(id)) => Some(read_open_file_verified(
                f,
                id,
                MAX_MANIFEST_BYTES,
                "manifest",
            )?),
            (None, None) => None,
            _ => {
                return Err(MongrelError::Security(format!(
                    "manifest descriptor state diverged for '{}'",
                    st.page_leaf
                )));
            }
        };
        let raw_bytes = match (&mut st.held_fds.2, &st.bundle_id.raw) {
            (Some(f), Some(id)) => Some(read_open_file_verified(f, id, max_page_bytes, "raw")?),
            (None, None) => None,
            _ => {
                return Err(MongrelError::Security(format!(
                    "raw sidecar descriptor state diverged for '{}'",
                    st.page_leaf
                )));
            }
        };
        if !verify_statted_bundle_unchanged(&st, max_page_bytes)? {
            return Err(MongrelError::Security(format!(
                "confined bundle for '{}' changed concurrently during read (TOCTOU)",
                st.page_leaf
            )));
        }
        let stable_bundle_id = bundle_safe_to_cache(&st.bundle_id).then_some(st.bundle_id);
        return Ok(ReadConfinedBundle {
            page_bytes,
            manifest_bytes,
            raw_bytes,
            rel_page_path: Some(st.rel_page_path.to_string_lossy().into_owned()),
            resolved_path: Some(st.resolved_path),
            canonical_path: st.canonical_path,
            stable_bundle_id,
        });
    }

    let bundle =
        mongrelkv::security::read_confined_page_bundle(page_path, allowed_dirs, max_page_bytes)?;

    Ok(ReadConfinedBundle {
        page_bytes: bundle.page_bytes,
        manifest_bytes: bundle.manifest_json,
        raw_bytes: bundle.raw_bytes,
        rel_page_path: None,
        resolved_path: None,
        canonical_path: None,
        stable_bundle_id: None,
    })
}

fn b_push_len_prefixed(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_static_digest_length_prefixes_nul_bearing_fingerprints() {
        let mut cfg_a = MongrelConfig::default();
        cfg_a.policy.expected_model_fingerprint = None;
        cfg_a.policy.expected_tokenizer_fingerprint = Some(String::new());
        cfg_a.policy.expected_adapter_fingerprint = Some("\0".to_string());

        let mut cfg_b = MongrelConfig::default();
        cfg_b.policy.expected_model_fingerprint = None;
        cfg_b.policy.expected_tokenizer_fingerprint = Some("\0\x01".to_string());
        cfg_b.policy.expected_adapter_fingerprint = None;

        let da = compute_policy_static_digest(&cfg_a).unwrap();
        let db = compute_policy_static_digest(&cfg_b).unwrap();
        assert_ne!(
            da, db,
            "distinct NUL-bearing policy fingerprints must never collide"
        );
    }

    #[cfg(unix)]
    #[test]
    fn read_confined_bundle_atomic_immune_to_swap_and_restore_toctou() {
        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "lux_mk_toctou_test_{}_{}",
            std::process::id(),
            nanos
        )));
        fs::create_dir_all(&dir.0).unwrap();

        let page_a = dir.0.join("page.mkkv");
        let backup_a = dir.0.join("backup_a.mkkv");
        let page_b = dir.0.join("page_b.mkkv");

        let bytes_a = b"MKKV_PAYLOAD_ALPHA_0123456789".to_vec();
        let bytes_b = b"MKKV_PAYLOAD_BRAVO_9876543210".to_vec();
        assert_eq!(bytes_a.len(), bytes_b.len());
        fs::write(&page_a, &bytes_a).unwrap();
        fs::hard_link(&page_a, &backup_a).unwrap();
        fs::write(&page_b, &bytes_b).unwrap();

        let allowed = vec![dir.0.clone()];

        // Case 0: Unmodified bundle reads exact bytes from the held descriptor.
        let statted0 = open_and_stat_confined_bundle(&page_a, &allowed, 1024 * 1024).unwrap();
        let read0 =
            read_confined_bundle_atomic(&page_a, &allowed, 1024 * 1024, Some(statted0)).unwrap();
        assert_eq!(read0.page_bytes, bytes_a);

        // Case 1: Swap page -> B and restore original A inode between open_and_stat and read.
        // Either ctime advances across the rename and read_confined_bundle_atomic fails closed
        // with Security, OR (within a same-tick clock window) it reads directly from A's held
        // open descriptor and returns A's exact bytes (NEVER B's bytes).
        let statted = open_and_stat_confined_bundle(&page_a, &allowed, 1024 * 1024).unwrap();
        fs::rename(&page_b, &page_a).unwrap();
        fs::rename(&backup_a, &page_a).unwrap();
        match read_confined_bundle_atomic(&page_a, &allowed, 1024 * 1024, Some(statted)) {
            Ok(read_res) => {
                assert_eq!(
                    read_res.page_bytes, bytes_a,
                    "must read from pre-opened A descriptor, never swapped B"
                );
            }
            Err(MongrelError::Security(_)) => {}
            Err(other) => panic!("unexpected non-security error on swap-and-restore: {other:?}"),
        }

        // Case 2: Swap page -> B and leave B in place -> closing check MUST fail closed.
        let page_c = dir.0.join("page_c.mkkv");
        fs::write(&page_c, &bytes_b).unwrap();
        let statted2 = open_and_stat_confined_bundle(&page_a, &allowed, 1024 * 1024).unwrap();
        fs::rename(&page_c, &page_a).unwrap();
        let err = read_confined_bundle_atomic(&page_a, &allowed, 1024 * 1024, Some(statted2))
            .err()
            .expect("swapped bundle must fail closed");
        assert!(matches!(err, MongrelError::Security(_)));

        // Case 3: In-place mutation of the exact same inode -> post-read fstat MUST fail closed.
        let statted3 = open_and_stat_confined_bundle(&page_a, &allowed, 1024 * 1024).unwrap();
        fs::write(&page_a, b"MKKV_PAYLOAD_ALPHA_0123456789_MODIFIED").unwrap();
        let err3 = read_confined_bundle_atomic(&page_a, &allowed, 1024 * 1024, Some(statted3))
            .err()
            .expect("in-place mutated inode must fail closed");
        assert!(matches!(err3, MongrelError::Security(_)));

        // Case 4: Same-size metadata mutation on the exact same inode -> post-read fstat MUST fail closed.
        let statted4 = open_and_stat_confined_bundle(&page_a, &allowed, 1024 * 1024).unwrap();
        let f = fs::OpenOptions::new().write(true).open(&page_a).unwrap();
        let shifted = UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        f.set_times(fs::FileTimes::new().set_modified(shifted))
            .unwrap();
        drop(f);
        let err4 = read_confined_bundle_atomic(&page_a, &allowed, 1024 * 1024, Some(statted4))
            .err()
            .expect("same-size mtime/ctime change on open inode must fail closed");
        assert!(matches!(err4, MongrelError::Security(_)));
    }
}
