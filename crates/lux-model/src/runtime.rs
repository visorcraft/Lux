//! End-to-end `LuxRuntime` orchestrating chunked prefill (bounded `lm_head` skip +
//! `logits_to_keep = 1`), greedy decode, lossless speculative decode (Prompt Lookup & Native MTP),
//! and both `PhotonSemigroup` and `Ragged` KV-cache engines.

use lux_kv::photon_semigroup::PhotonSemigroupConfig;
use lux_kv::ragged::RaggedConfig;
use lux_verified_core::state_machine::{fixes_fixed, Fixes};

use crate::forward::{
    forward_transformer, KvCacheMode, LogitsMode, ModelCache, TransformerWeights,
};
use crate::mongrelkv::{
    hydrate_cache, hydrate_cache_from_path, HydrationReport, MongrelConfig, MongrelError,
    MongrelHydratedCache, MongrelHydratedCacheStats, MongrelRequest, VerifiedMongrelPage,
};
use crate::mtp_drafter::NativeMtpDrafter;
use crate::spec_decode::{
    argmax_first_f32, verify_greedy_draft_logits, PromptLookupDrafter, SpeculativeStats,
};
use crate::ModelError;

/// Configuration for [`LuxRuntime`].
#[derive(Clone)]
pub struct RuntimeConfig {
    pub cache_mode: KvCacheMode,
    pub prefill_chunk_size: usize,
    pub top_k_blocks: Option<usize>,
    pub speculative_draft_k: usize,
    pub pld_max_ngram: usize,
    pub pld_min_ngram: usize,
    pub eos_token_id: Option<u32>,
    pub fixes: Fixes,
}

impl std::fmt::Debug for RuntimeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeConfig")
            .field("cache_mode", &self.cache_mode)
            .field("prefill_chunk_size", &self.prefill_chunk_size)
            .field("top_k_blocks", &self.top_k_blocks)
            .field("speculative_draft_k", &self.speculative_draft_k)
            .field("eos_token_id", &self.eos_token_id)
            .finish()
    }
}

impl RuntimeConfig {
    pub fn photon_semigroup(cfg: PhotonSemigroupConfig) -> Self {
        Self {
            cache_mode: KvCacheMode::PhotonSemigroup(Box::new(cfg)),
            prefill_chunk_size: 512,
            top_k_blocks: None,
            speculative_draft_k: 4,
            pld_max_ngram: 5,
            pld_min_ngram: 1,
            eos_token_id: None,
            fixes: fixes_fixed(),
        }
    }

    pub fn ragged(cfg: RaggedConfig) -> Self {
        Self {
            cache_mode: KvCacheMode::Ragged(cfg),
            prefill_chunk_size: 512,
            top_k_blocks: None,
            speculative_draft_k: 4,
            pld_max_ngram: 5,
            pld_min_ngram: 1,
            eos_token_id: None,
            fixes: fixes_fixed(),
        }
    }
}

/// Output and telemetry from a generation run.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationResult {
    pub prompt_len: usize,
    pub generated_tokens: Vec<u32>,
    pub full_sequence: Vec<u32>,
    pub forward_passes: usize,
    pub prefill_chunks: usize,
    pub spec_stats: Option<SpeculativeStats>,
}

/// Pure-Rust CPU inference orchestrator for Lux v1.0.
pub struct LuxRuntime {
    weights: TransformerWeights,
    config: RuntimeConfig,
    mtp_drafter: Option<NativeMtpDrafter>,
    mongrel_hydrated_cache: MongrelHydratedCache,
}

impl LuxRuntime {
    pub fn new(weights: TransformerWeights, config: RuntimeConfig) -> Self {
        Self {
            weights,
            config,
            mtp_drafter: None,
            mongrel_hydrated_cache: MongrelHydratedCache::new(),
        }
    }

    /// Returns a handle to this runtime's bounded hydrated MongrelKV tensor cache.
    pub fn mongrel_hydrated_cache(&self) -> &MongrelHydratedCache {
        &self.mongrel_hydrated_cache
    }

    /// Returns live hit/miss/eviction telemetry for this runtime's hydrated MongrelKV cache.
    pub fn mongrel_hydrated_cache_stats(&self) -> MongrelHydratedCacheStats {
        self.mongrel_hydrated_cache.stats()
    }

    /// Clears all entries in this runtime's hydrated MongrelKV cache.
    pub fn invalidate_mongrel_hydrated_cache(&self) {
        self.mongrel_hydrated_cache.clear();
    }

    /// TOCTOU-safe stat-verified hydrated-first MongrelKV page loader and atomic hydrator.
    pub fn hydrate_mongrelkv_from_path(
        &self,
        cache: &mut ModelCache,
        req: &MongrelRequest,
        cfg: &MongrelConfig,
    ) -> Result<HydrationReport, ModelError> {
        hydrate_cache_from_path(&self.weights, cache, &self.mongrel_hydrated_cache, req, cfg)
    }

    pub fn with_mtp_drafter(mut self, drafter: NativeMtpDrafter) -> Self {
        self.mtp_drafter = Some(drafter);
        self
    }

    pub fn weights(&self) -> &TransformerWeights {
        &self.weights
    }

    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    pub fn new_cache(
        &self,
        ring_slots: usize,
        track_semigroup_history: bool,
    ) -> Result<ModelCache, ModelError> {
        ModelCache::new(
            &self.weights,
            &self.config.cache_mode,
            self.config.top_k_blocks,
            ring_slots,
            track_semigroup_history,
        )
    }

    /// Runs chunked prefill over `prompt` starting at `start_pos` with bounded `lm_head`:
    /// - Intermediate chunks execute with `LogitsMode::Skip` (0 logit bytes allocated).
    /// - Final chunk executes with `LogitsMode::LastOnly` (`logits_to_keep = 1`).
    ///
    /// Returns `(last_logits[vocab_size], last_hidden[hidden_size], num_chunks)`.
    pub fn prefill_from_offset(
        &self,
        prompt: &[u32],
        start_pos: u64,
        cache: &mut ModelCache,
    ) -> Result<(Vec<f32>, Vec<f32>, usize), ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::InvalidConfig("prompt must be non-empty".into()));
        }
        let chunk_sz = self.config.prefill_chunk_size.max(1);
        let mut start = 0usize;
        let mut chunks = 0usize;
        let mut last_logits = None;
        let mut last_hidden = None;

        while start < prompt.len() {
            let end = (start + chunk_sz).min(prompt.len());
            let is_last = end >= prompt.len();
            let pos: Vec<u64> = (start as u64..end as u64).map(|p| start_pos + p).collect();
            let mode = if is_last {
                LogitsMode::LastOnly
            } else {
                LogitsMode::Skip
            };
            let out = forward_transformer(
                &self.weights,
                cache,
                &prompt[start..end],
                &pos,
                mode,
                false,
                false,
                false,
            )?;
            chunks += 1;
            if is_last {
                last_logits = out.logits;
                last_hidden = Some(out.last_hidden);
            } else {
                debug_assert!(out.logits.is_none());
            }
            start = end;
        }

        let logits =
            last_logits.ok_or(ModelError::ShapeMismatch("missing final prefill logits"))?;
        let hidden =
            last_hidden.ok_or(ModelError::ShapeMismatch("missing final prefill hidden"))?;
        Ok((logits, hidden, chunks))
    }

    /// Runs chunked prefill over `prompt` starting at position 0.
    pub fn prefill(
        &self,
        prompt: &[u32],
        cache: &mut ModelCache,
    ) -> Result<(Vec<f32>, Vec<f32>, usize), ModelError> {
        self.prefill_from_offset(prompt, 0, cache)
    }

    /// Hydrates a verified MongrelKV page at `pos_offset == 0` into a fresh isolated cache and
    /// runs deterministic greedy decoding over `query_prompt`.
    pub fn generate_greedy_with_mongrel_kv(
        &self,
        query_prompt: &[u32],
        max_new_tokens: usize,
        page: &VerifiedMongrelPage,
    ) -> Result<(GenerationResult, HydrationReport), ModelError> {
        self.generate_greedy_with_prefilled_and_mongrel_kv(&[], query_prompt, max_new_tokens, page)
    }

    /// Loads, stat-verifies (hydrated-first), and hydrates a confined MongrelKV page from disk
    /// at `pos_offset == 0`, then runs deterministic greedy decoding over `query_prompt`.
    pub fn generate_greedy_with_mongrel_kv_from_path(
        &self,
        query_prompt: &[u32],
        max_new_tokens: usize,
        req: &MongrelRequest,
        cfg: &MongrelConfig,
    ) -> Result<(GenerationResult, HydrationReport), ModelError> {
        self.generate_greedy_with_prefilled_and_mongrel_kv_from_path(
            &[],
            query_prompt,
            max_new_tokens,
            req,
            cfg,
        )
    }

    /// Optionally prefills `prefix_prompt` at `[0..pos_offset)`, loads and hydrates a confined
    /// MongrelKV page via the TOCTOU-safe stat-verified hydrated-first fast path, prefills
    /// `query_prompt`, and runs deterministic single-token greedy decoding.
    pub fn generate_greedy_with_prefilled_and_mongrel_kv_from_path(
        &self,
        prefix_prompt: &[u32],
        query_prompt: &[u32],
        max_new_tokens: usize,
        req: &MongrelRequest,
        cfg: &MongrelConfig,
    ) -> Result<(GenerationResult, HydrationReport), ModelError> {
        if query_prompt.is_empty() {
            return Err(ModelError::InvalidConfig(
                "query_prompt must be non-empty".into(),
            ));
        }
        if prefix_prompt.len() != req.pos_offset as usize {
            return Err(MongrelError::Validation(format!(
                "prefix_prompt length ({}) != request pos_offset ({})",
                prefix_prompt.len(),
                req.pos_offset
            ))
            .into());
        }

        let mut cache = self.new_cache(0, false)?;
        let mut prefill_chunks = 0usize;
        if !prefix_prompt.is_empty() {
            let (_, _, pre_chunks) = self.prefill_from_offset(prefix_prompt, 0, &mut cache)?;
            prefill_chunks += pre_chunks;
        }
        let report = self.hydrate_mongrelkv_from_path(&mut cache, req, cfg)?;
        let page_end = (report.pos_offset as usize)
            .checked_add(report.n_tokens as usize)
            .ok_or_else(|| MongrelError::Validation("pos_offset + n_tokens overflow".into()))?;
        let total_needed = page_end
            .checked_add(query_prompt.len())
            .and_then(|v| v.checked_add(max_new_tokens))
            .ok_or_else(|| MongrelError::Validation("context length overflow".into()))?;
        if total_needed > self.weights.profile.max_position_embeddings {
            return Err(MongrelError::Geometry(format!(
                "total tokens ({total_needed}) exceed max_position_embeddings ({})",
                self.weights.profile.max_position_embeddings
            ))
            .into());
        }
        if self
            .weights
            .profile
            .layer_types
            .contains(&crate::profile::LayerKind::SlidingAttention)
            && total_needed > self.weights.profile.sliding_window
        {
            return Err(MongrelError::Geometry(format!(
                "total tokens ({total_needed}) exceed SWA sliding_window ({})",
                self.weights.profile.sliding_window
            ))
            .into());
        }

        self.finish_greedy_after_hydration(
            &mut cache,
            page_end,
            prefill_chunks,
            query_prompt,
            max_new_tokens,
            report,
        )
    }

    fn finish_greedy_after_hydration(
        &self,
        cache: &mut ModelCache,
        page_end: usize,
        mut prefill_chunks: usize,
        query_prompt: &[u32],
        max_new_tokens: usize,
        report: HydrationReport,
    ) -> Result<(GenerationResult, HydrationReport), ModelError> {
        let (last_logits, _last_hidden, q_chunks) =
            self.prefill_from_offset(query_prompt, page_end as u64, cache)?;
        prefill_chunks += q_chunks;
        let mut forward_passes = prefill_chunks;

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok((
                GenerationResult {
                    prompt_len: query_prompt.len(),
                    generated_tokens: generated,
                    full_sequence: query_prompt.to_vec(),
                    forward_passes,
                    prefill_chunks,
                    spec_stats: None,
                },
                report,
            ));
        }

        let mut cur_pos = (page_end + query_prompt.len()) as u64;
        let mut next_tok = argmax_first_f32(&last_logits);
        while generated.len() < max_new_tokens {
            generated.push(next_tok);
            if self.config.eos_token_id == Some(next_tok) || generated.len() >= max_new_tokens {
                break;
            }
            let out = forward_transformer(
                &self.weights,
                cache,
                &[next_tok],
                &[cur_pos],
                LogitsMode::LastOnly,
                false,
                false,
                false,
            )?;
            forward_passes += 1;
            cur_pos += 1;
            let row = out
                .logits
                .as_deref()
                .ok_or(ModelError::ShapeMismatch("missing decode logits"))?;
            next_tok = argmax_first_f32(row);
        }

        let mut full_sequence = Vec::with_capacity(query_prompt.len() + generated.len());
        full_sequence.extend_from_slice(query_prompt);
        full_sequence.extend_from_slice(&generated);

        Ok((
            GenerationResult {
                prompt_len: query_prompt.len(),
                generated_tokens: generated,
                full_sequence,
                forward_passes,
                prefill_chunks,
                spec_stats: None,
            },
            report,
        ))
    }

    /// Optionally prefills `prefix_prompt` at `[0..pos_offset)`, hydrates a verified MongrelKV
    /// page atomically at `[pos_offset..pos_offset + n_tokens)`, prefills `query_prompt`, and
    /// runs deterministic single-token greedy decoding (no speculative drafting on hydrated slots).
    pub fn generate_greedy_with_prefilled_and_mongrel_kv(
        &self,
        prefix_prompt: &[u32],
        query_prompt: &[u32],
        max_new_tokens: usize,
        page: &VerifiedMongrelPage,
    ) -> Result<(GenerationResult, HydrationReport), ModelError> {
        if query_prompt.is_empty() {
            return Err(ModelError::InvalidConfig(
                "query_prompt must be non-empty".into(),
            ));
        }
        if prefix_prompt.len() != page.pos_offset as usize {
            return Err(MongrelError::Validation(format!(
                "prefix_prompt length ({}) != page pos_offset ({})",
                prefix_prompt.len(),
                page.pos_offset
            ))
            .into());
        }
        let page_end = page.end_pos()?;
        let total_needed = page_end
            .checked_add(query_prompt.len())
            .and_then(|v| v.checked_add(max_new_tokens))
            .ok_or_else(|| MongrelError::Validation("context length overflow".into()))?;
        if total_needed > self.weights.profile.max_position_embeddings {
            return Err(MongrelError::Geometry(format!(
                "total tokens ({total_needed}) exceed max_position_embeddings ({})",
                self.weights.profile.max_position_embeddings
            ))
            .into());
        }
        if self
            .weights
            .profile
            .layer_types
            .contains(&crate::profile::LayerKind::SlidingAttention)
            && total_needed > self.weights.profile.sliding_window
        {
            return Err(MongrelError::Geometry(format!(
                "total tokens ({total_needed}) exceed SWA sliding_window ({})",
                self.weights.profile.sliding_window
            ))
            .into());
        }

        let mut cache = self.new_cache(0, false)?;
        let mut prefill_chunks = 0usize;
        if !prefix_prompt.is_empty() {
            let (_, _, pre_chunks) = self.prefill_from_offset(prefix_prompt, 0, &mut cache)?;
            prefill_chunks += pre_chunks;
        }
        let report = hydrate_cache(&self.weights, &mut cache, page)?;
        let (last_logits, _last_hidden, q_chunks) =
            self.prefill_from_offset(query_prompt, page_end as u64, &mut cache)?;
        prefill_chunks += q_chunks;
        let mut forward_passes = prefill_chunks;

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok((
                GenerationResult {
                    prompt_len: query_prompt.len(),
                    generated_tokens: generated,
                    full_sequence: query_prompt.to_vec(),
                    forward_passes,
                    prefill_chunks,
                    spec_stats: None,
                },
                report,
            ));
        }

        let mut cur_pos = (page_end + query_prompt.len()) as u64;
        let mut next_tok = argmax_first_f32(&last_logits);
        while generated.len() < max_new_tokens {
            generated.push(next_tok);
            if self.config.eos_token_id == Some(next_tok) || generated.len() >= max_new_tokens {
                break;
            }
            let out = forward_transformer(
                &self.weights,
                &mut cache,
                &[next_tok],
                &[cur_pos],
                LogitsMode::LastOnly,
                false,
                false,
                false,
            )?;
            forward_passes += 1;
            cur_pos += 1;
            let row = out
                .logits
                .as_deref()
                .ok_or(ModelError::ShapeMismatch("missing decode logits"))?;
            next_tok = argmax_first_f32(row);
        }

        let mut full_sequence = Vec::with_capacity(query_prompt.len() + generated.len());
        full_sequence.extend_from_slice(query_prompt);
        full_sequence.extend_from_slice(&generated);

        Ok((
            GenerationResult {
                prompt_len: query_prompt.len(),
                generated_tokens: generated,
                full_sequence,
                forward_passes,
                prefill_chunks,
                spec_stats: None,
            },
            report,
        ))
    }

    /// Runs chunked prefill followed by deterministic single-token greedy decoding.
    pub fn generate_greedy(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
    ) -> Result<GenerationResult, ModelError> {
        let mut cache = self.new_cache(0, false)?;
        let (last_logits, _last_hidden, prefill_chunks) = self.prefill(prompt, &mut cache)?;
        let mut forward_passes = prefill_chunks;

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(GenerationResult {
                prompt_len: prompt.len(),
                generated_tokens: generated,
                full_sequence: prompt.to_vec(),
                forward_passes,
                prefill_chunks,
                spec_stats: None,
            });
        }

        let mut cur_pos = prompt.len() as u64;
        let mut next_tok = argmax_first_f32(&last_logits);

        while generated.len() < max_new_tokens {
            generated.push(next_tok);
            if self.config.eos_token_id == Some(next_tok) || generated.len() >= max_new_tokens {
                break;
            }
            let out = forward_transformer(
                &self.weights,
                &mut cache,
                &[next_tok],
                &[cur_pos],
                LogitsMode::LastOnly,
                false,
                false,
                false,
            )?;
            forward_passes += 1;
            cur_pos += 1;
            let row = out
                .logits
                .as_deref()
                .ok_or(ModelError::ShapeMismatch("missing decode logits"))?;
            next_tok = argmax_first_f32(row);
        }

        let mut full_sequence = Vec::with_capacity(prompt.len() + generated.len());
        full_sequence.extend_from_slice(prompt);
        full_sequence.extend_from_slice(&generated);

        Ok(GenerationResult {
            prompt_len: prompt.len(),
            generated_tokens: generated,
            full_sequence,
            forward_passes,
            prefill_chunks,
            spec_stats: None,
        })
    }

    /// Runs chunked prefill followed by exact lossless speculative decoding using
    /// [`PromptLookupDrafter`] + O(1) DeltaNet ring rollback + KV rollback.
    pub fn generate_speculative_pld(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
    ) -> Result<GenerationResult, ModelError> {
        let draft_k = self.config.speculative_draft_k.max(1);
        let mut cache = self.new_cache(draft_k, true)?;
        let (last_logits, _last_hidden, prefill_chunks) = self.prefill(prompt, &mut cache)?;
        let mut forward_passes = prefill_chunks;

        let mut pld = PromptLookupDrafter::new(
            prompt,
            self.config.pld_max_ngram,
            self.config.pld_min_ngram,
            draft_k,
        )?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut stats = SpeculativeStats::default();
        if max_new_tokens == 0 {
            return Ok(GenerationResult {
                prompt_len: prompt.len(),
                generated_tokens: generated,
                full_sequence: prompt.to_vec(),
                forward_passes,
                prefill_chunks,
                spec_stats: Some(stats),
            });
        }

        let vocab_size = self.weights.profile.vocab_size;
        let mut cur_pos = prompt.len() as u64;
        let mut next_tok = argmax_first_f32(&last_logits);
        let mut full_seq = prompt.to_vec();

        while generated.len() < max_new_tokens {
            generated.push(next_tok);
            full_seq.push(next_tok);
            pld.append_token(next_tok);

            if self.config.eos_token_id == Some(next_tok) || generated.len() >= max_new_tokens {
                break;
            }

            let remaining = max_new_tokens - generated.len();
            let want_k = draft_k.min(remaining);
            let draft = if remaining >= 2 {
                pld.propose(&full_seq, Some(want_k))
            } else {
                Vec::new()
            };

            if !draft.is_empty() {
                let k = draft.len();
                let mut verify_in = Vec::with_capacity(k + 1);
                verify_in.push(next_tok);
                verify_in.extend_from_slice(&draft);
                let verify_pos: Vec<u64> = (0..=k).map(|i| cur_pos + (i as u64)).collect();

                let out = forward_transformer(
                    &self.weights,
                    &mut cache,
                    &verify_in,
                    &verify_pos,
                    LogitsMode::All,
                    false,
                    true,
                    true,
                )?;
                forward_passes += 1;
                stats.total_verify_passes += 1;
                stats.total_drafted_tokens += k;

                let logits = out
                    .logits
                    .as_deref()
                    .ok_or(ModelError::ShapeMismatch("missing verify logits"))?;
                let (emitted, accepted) = verify_greedy_draft_logits(
                    &draft,
                    logits,
                    vocab_size,
                    self.config.eos_token_id,
                    self.config.fixes,
                )?;
                stats.total_accepted_tokens += accepted;

                // Roll back rejected inputs `[accepted + 1 .. k + 1)`
                let n_committed_inputs = accepted + 1;
                let n_rejected = (k + 1) - n_committed_inputs;
                let dn_step = (n_rejected > 0).then_some(accepted);
                cache.rollback_tokens(n_rejected, dn_step)?;
                cur_pos += n_committed_inputs as u64;

                // Append accepted draft tokens `emitted[0..accepted]`
                for &tok_ok in &emitted[..accepted] {
                    if generated.len() < max_new_tokens {
                        generated.push(tok_ok);
                        full_seq.push(tok_ok);
                        pld.append_token(tok_ok);
                    }
                }
                next_tok = emitted[accepted];
            } else {
                let out = forward_transformer(
                    &self.weights,
                    &mut cache,
                    &[next_tok],
                    &[cur_pos],
                    LogitsMode::LastOnly,
                    false,
                    false,
                    false,
                )?;
                forward_passes += 1;
                stats.total_single_passes += 1;
                cur_pos += 1;
                let row = out
                    .logits
                    .as_deref()
                    .ok_or(ModelError::ShapeMismatch("missing single-step logits"))?;
                next_tok = argmax_first_f32(row);
            }
        }

        stats.total_generated_tokens = generated.len();
        Ok(GenerationResult {
            prompt_len: prompt.len(),
            generated_tokens: generated,
            full_sequence: full_seq,
            forward_passes,
            prefill_chunks,
            spec_stats: Some(stats),
        })
    }

    /// Runs chunked prefill followed by exact lossless speculative decoding using the attached
    /// [`NativeMtpDrafter`] (`commit_step0 = true`, verified `MtpState` transitions, O(1) DeltaNet
    /// ring rollback).
    pub fn generate_speculative_mtp(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
    ) -> Result<GenerationResult, ModelError> {
        if self.mtp_drafter.is_none() {
            return Err(ModelError::InvalidConfig(
                "generate_speculative_mtp requires an attached NativeMtpDrafter".into(),
            ));
        }
        let draft_k = self.config.speculative_draft_k.max(1);
        let mut cache = self.new_cache(draft_k, true)?;
        let (last_logits, mut last_hidden, prefill_chunks) = self.prefill(prompt, &mut cache)?;
        let mut forward_passes = prefill_chunks;

        if let Some(ref mut mtp) = self.mtp_drafter {
            mtp.reset();
        }

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut stats = SpeculativeStats::default();
        if max_new_tokens == 0 {
            return Ok(GenerationResult {
                prompt_len: prompt.len(),
                generated_tokens: generated,
                full_sequence: prompt.to_vec(),
                forward_passes,
                prefill_chunks,
                spec_stats: Some(stats),
            });
        }

        let vocab_size = self.weights.profile.vocab_size;
        let hidden_size = self.weights.profile.hidden_size;
        let mut cur_pos = prompt.len() as u64;
        let mut next_tok = argmax_first_f32(&last_logits);
        let mut full_seq = prompt.to_vec();

        while generated.len() < max_new_tokens {
            generated.push(next_tok);
            full_seq.push(next_tok);

            if self.config.eos_token_id == Some(next_tok) || generated.len() >= max_new_tokens {
                break;
            }

            let remaining = max_new_tokens - generated.len();
            let want_k = draft_k.min(remaining);
            let mtp_has_room = self
                .mtp_drafter
                .as_ref()
                .is_some_and(|m| m.kv_len() + want_k <= m.kv_cap());

            if remaining >= 2 && mtp_has_room {
                let draft = {
                    let mtp = self.mtp_drafter.as_mut().unwrap();
                    mtp.propose_k_tokens(
                        next_tok,
                        &last_hidden,
                        cur_pos,
                        want_k,
                        true,
                        &self.weights.embed_tokens,
                        &self.weights.lm_head,
                    )?
                };
                let k = draft.len();
                let mut verify_in = Vec::with_capacity(k + 1);
                verify_in.push(next_tok);
                verify_in.extend_from_slice(&draft);
                let verify_pos: Vec<u64> = (0..=k).map(|i| cur_pos + (i as u64)).collect();

                let out = forward_transformer(
                    &self.weights,
                    &mut cache,
                    &verify_in,
                    &verify_pos,
                    LogitsMode::All,
                    true,
                    true,
                    true,
                )?;
                forward_passes += 1;
                stats.total_verify_passes += 1;
                stats.total_drafted_tokens += k;

                let logits = out
                    .logits
                    .as_deref()
                    .ok_or(ModelError::ShapeMismatch("missing verify logits"))?;
                let all_h = out
                    .all_hidden
                    .as_deref()
                    .ok_or(ModelError::ShapeMismatch("missing verify hidden states"))?;
                let (emitted, accepted) = verify_greedy_draft_logits(
                    &draft,
                    logits,
                    vocab_size,
                    self.config.eos_token_id,
                    self.config.fixes,
                )?;
                stats.total_accepted_tokens += accepted;

                let n_committed_inputs = accepted + 1;
                let n_rejected = (k + 1) - n_committed_inputs;
                let dn_step = (n_rejected > 0).then_some(accepted);
                cache.rollback_tokens(n_rejected, dn_step)?;

                // Step 0 `(next_tok, last_hidden)` was committed by `commit_step0 = true`.
                // Ingest newly accepted draft tokens `emitted[0..accepted]` paired with `all_h[0..accepted]`.
                if accepted > 0 {
                    let mtp = self.mtp_drafter.as_mut().unwrap();
                    if mtp.kv_len() + accepted <= mtp.kv_cap() {
                        let _ = mtp.ingest_accepted(
                            &emitted[..accepted],
                            &all_h[..accepted * hidden_size],
                            cur_pos + 1,
                            &self.weights.embed_tokens,
                        )?;
                    }
                }

                cur_pos += n_committed_inputs as u64;
                for &tok_ok in &emitted[..accepted] {
                    if generated.len() < max_new_tokens {
                        generated.push(tok_ok);
                        full_seq.push(tok_ok);
                    }
                }
                next_tok = emitted[accepted];
                last_hidden = all_h[accepted * hidden_size..(accepted + 1) * hidden_size].to_vec();
            } else {
                let out = forward_transformer(
                    &self.weights,
                    &mut cache,
                    &[next_tok],
                    &[cur_pos],
                    LogitsMode::LastOnly,
                    false,
                    false,
                    false,
                )?;
                forward_passes += 1;
                stats.total_single_passes += 1;
                cur_pos += 1;
                let row = out
                    .logits
                    .as_deref()
                    .ok_or(ModelError::ShapeMismatch("missing single-step logits"))?;
                next_tok = argmax_first_f32(row);
                last_hidden = out.last_hidden;
            }
        }

        stats.total_generated_tokens = generated.len();
        Ok(GenerationResult {
            prompt_len: prompt.len(),
            generated_tokens: generated,
            full_sequence: full_seq,
            forward_passes,
            prefill_chunks,
            spec_stats: Some(stats),
        })
    }
}
