use serde::{Deserialize, Serialize, Serializer};
use std::path::PathBuf;

// Default values for sampling params. These are the llama.cpp defaults; we
// keep them in one place so `ModelConfig`, `ModelRequest`, and any future
// DTO all share a single source of truth (visible via `pub` for serde
// `#[serde(default = "...")]` callers in other modules).
pub fn default_temperature() -> f32 {
    0.6
}
pub fn default_top_p() -> f32 {
    0.95
}
pub fn default_top_k() -> i32 {
    40
}
pub fn default_min_p() -> f32 {
    0.0
}
pub fn default_presence_penalty() -> f32 {
    0.0
}
pub fn default_repeat_penalty() -> f32 {
    1.0
}
fn default_context() -> u32 {
    4096
}

fn is_none_or_empty_path(path: &PathBuf) -> bool {
    path.as_os_str().is_empty()
}

fn is_default_context(context: &u32) -> bool {
    *context == 4096
}

fn is_default_temperature(value: &f32) -> bool {
    (*value - default_temperature()).abs() <= f32::EPSILON
}

fn is_default_top_p(value: &f32) -> bool {
    (*value - default_top_p()).abs() <= f32::EPSILON
}

fn is_default_top_k(value: &i32) -> bool {
    *value == default_top_k()
}

fn is_default_min_p(value: &f32) -> bool {
    (*value - default_min_p()).abs() <= f32::EPSILON
}

fn is_default_presence_penalty(value: &f32) -> bool {
    (*value - default_presence_penalty()).abs() <= f32::EPSILON
}

fn is_default_repeat_penalty(value: &f32) -> bool {
    (*value - default_repeat_penalty()).abs() <= f32::EPSILON
}

fn is_default_weights_format(value: &WeightsFormat) -> bool {
    *value == WeightsFormat::default()
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

#[derive(Serialize)]
struct SlimGgufMeta<'a> {
    max_context: u32,
    n_layers: u32,
    n_embd: u32,
    n_head: u32,
    n_head_kv: u32,
    key_length: u32,
    key_length_swa: u32,
    full_kv_heads: u64,
    swa_kv_heads: u64,
    kv_heads_total: u64,
    sliding_window: u32,
    file_size: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    expert_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expert_used_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quant_label: Option<&'a String>,
}

impl<'a> From<&'a crate::vram::estimator::GgufMeta> for SlimGgufMeta<'a> {
    fn from(meta: &'a crate::vram::estimator::GgufMeta) -> Self {
        Self {
            max_context: meta.max_context,
            n_layers: meta.n_layers,
            n_embd: meta.n_embd,
            n_head: meta.n_head,
            n_head_kv: meta.n_head_kv,
            key_length: meta.key_length,
            key_length_swa: meta.key_length_swa,
            full_kv_heads: meta.full_kv_heads,
            swa_kv_heads: meta.swa_kv_heads,
            kv_heads_total: meta.kv_heads_total,
            sliding_window: meta.sliding_window,
            file_size: meta.file_size,
            expert_count: meta.expert_count,
            expert_used_count: meta.expert_used_count,
            quant_label: meta.quant_label.as_ref(),
        }
    }
}

fn serialize_slim_gguf_meta<S>(
    meta: &Option<crate::vram::estimator::GgufMeta>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    match meta {
        Some(meta) => SlimGgufMeta::from(meta).serialize(serializer),
        None => serializer.serialize_none(),
    }
}

/// Weights file format. Drives the argv style used when spawning the backend.
///
/// - `Gguf` → llama.cpp-style (`-m <file> -c <ctx> --port ...`)
/// - `Safetensors` → vLLM-style (`--model <dir> --port ... --max-model-len <ctx>`)
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum WeightsFormat {
    #[default]
    Gguf,
    Safetensors,
    /// Native Radiance .rad container with an OpenAI-compatible server.
    Radiance,
}

/// Runtime state of a model.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub enum ModelState {
    #[default]
    Idle,
    Loading,
    Running,
    Error(String),
}

/// How llama.cpp splits the model across multiple GPUs.
/// Maps 1:1 to `--split-mode {none|layer|row}`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SplitMode {
    /// Single GPU only (model must fit).
    None,
    /// Pipeline parallelism — each GPU holds a contiguous range of layers.
    /// Default. Low inter-GPU traffic.
    Layer,
    /// Split each tensor row-wise across GPUs.
    Row,
    /// Tensor parallelism — split each tensor across GPUs and run all of them
    /// in parallel. Generally fastest when supported but bandwidth-sensitive.
    /// In current llama.cpp this is a distinct mode from `row`.
    Tensor,
}

impl SplitMode {
    /// The literal string llama.cpp expects on the command line.
    pub fn as_arg(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Layer => "layer",
            Self::Row => "row",
            Self::Tensor => "tensor",
        }
    }
}

/// `--reasoning-format` enum exactly matching `common_reasoning_format` in
/// llama.cpp (`common/common.h`). The comment there says not to extend the
/// enum "unless you absolutely have to," so we mirror the four values
/// verbatim. Controls how thought tags are returned in the response
/// (orthogonal to `--reasoning on|off|auto`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ReasoningFormat {
    None,
    Auto,
    Deepseek,
    DeepseekLegacy,
}

impl ReasoningFormat {
    /// The literal string llama-server expects on the command line.
    pub fn as_arg(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Auto => "auto",
            Self::Deepseek => "deepseek",
            Self::DeepseekLegacy => "deepseek-legacy",
        }
    }

    pub fn from_cli(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "auto" => Some(Self::Auto),
            "deepseek" => Some(Self::Deepseek),
            "deepseek-legacy" => Some(Self::DeepseekLegacy),
            _ => None,
        }
    }
}

/// KV-cache quantization. Applies to llama.cpp (`--cache-type-{k,v}`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CacheType {
    F32,
    #[default]
    F16,
    Bf16,
    Q8_0,
    Q5_1,
    Q5_0,
    Q4_1,
    #[serde(rename = "iq4_nl")]
    Iq4Nl,
    Q4_0,
}

impl CacheType {
    /// Higher expected fidelity first; ordering within a precision tier is
    /// model-dependent rather than a guarantee about answer quality.
    pub const ALL: [Self; 9] = [
        Self::F32,
        Self::F16,
        Self::Bf16,
        Self::Q8_0,
        Self::Q5_1,
        Self::Q5_0,
        Self::Q4_1,
        Self::Iq4Nl,
        Self::Q4_0,
    ];

    /// The literal string llama.cpp expects on the command line.
    pub fn as_arg(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q5_1 => "q5_1",
            Self::Q5_0 => "q5_0",
            Self::Q4_1 => "q4_1",
            Self::Iq4Nl => "iq4_nl",
            Self::Q4_0 => "q4_0",
        }
    }

    pub fn is_quantized(&self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::Bf16)
    }

    /// GGML block bytes and element count, including scales and offsets.
    pub fn storage(&self) -> (u64, u64) {
        match self {
            Self::F32 => (4, 1),
            Self::F16 | Self::Bf16 => (2, 1),
            Self::Q8_0 => (34, 32),
            Self::Q5_1 => (24, 32),
            Self::Q5_0 => (22, 32),
            Self::Q4_1 => (20, 32),
            Self::Iq4Nl | Self::Q4_0 => (18, 32),
        }
    }

    pub fn bytes_per_element(&self) -> f64 {
        let (bytes, elements) = self.storage();
        bytes as f64 / elements as f64
    }
}

/// Native Strata configuration and measured CUDA admission budget.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StrataConfig {
    /// Native Strata server JSON; the engine owns expert and KV placement.
    pub config: PathBuf,
    /// Measured total backend GPU footprint, including vision and scratch.
    pub vram_mib: u64,
    #[serde(default)]
    pub gpu: usize,
}

/// Self-contained per-model configuration. No external framework entity.
///
/// `Default` produces a blank GGUF model with llama.cpp's sampling defaults
/// and no binary / model / port set, so callers can use partial struct
/// literals without re-listing every field.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelConfig {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,

    #[serde(default, skip_serializing_if = "is_default_weights_format")]
    pub weights_format: WeightsFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strata: Option<StrataConfig>,
    /// If set, looked up in the presets table at spawn time to get the actual
    /// binary path. If `None`, `binary` below is used verbatim. Lets you
    /// change a binary once (e.g. rebuild llama.cpp) and have every model
    /// pick it up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_preset: Option<String>,
    #[serde(default, skip_serializing_if = "is_none_or_empty_path")]
    pub binary: PathBuf,
    pub model_path: PathBuf,
    /// `--mmproj FILE`. Required by llama.cpp for GGUF vision inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_args: Vec<String>,

    #[serde(
        default = "default_context",
        skip_serializing_if = "is_default_context"
    )]
    pub context: u32,
    #[serde(
        default = "default_temperature",
        skip_serializing_if = "is_default_temperature"
    )]
    pub temperature: f32,
    /// Per-model upstream idle timeout. None inherits the watchdog setting;
    /// Some(0) permits arbitrarily long prefill/non-streaming completions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_idle_timeout_secs: Option<u64>,
    #[serde(default = "default_top_p", skip_serializing_if = "is_default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_top_k", skip_serializing_if = "is_default_top_k")]
    pub top_k: i32,
    #[serde(default = "default_min_p", skip_serializing_if = "is_default_min_p")]
    pub min_p: f32,
    #[serde(
        default = "default_presence_penalty",
        skip_serializing_if = "is_default_presence_penalty"
    )]
    pub presence_penalty: f32,
    #[serde(
        default = "default_repeat_penalty",
        skip_serializing_if = "is_default_repeat_penalty"
    )]
    pub repeat_penalty: f32,

    // llama.cpp runtime flags. Placement is intentionally router-owned:
    // llama-fit-params chooses layer/split/expert placement at load time.
    #[serde(default, skip_serializing_if = "is_false")]
    pub flash_attn: bool,
    /// Run on a CPU-capable backend without GPU admission or fit.
    /// For GGUF this also disables draft and projector offload.
    #[serde(default, skip_serializing_if = "is_false")]
    pub cpu_only: bool,
    /// Use only an integrated Vulkan GPU, independently of discrete-GPU media.
    #[serde(default, skip_serializing_if = "is_false")]
    pub igpu_only: bool,
    #[serde(skip)]
    pub n_gpu_layers: Option<u32>,
    /// Legacy/internal only. Manual MoE expert placement is not accepted from
    /// persisted config; llama-fit-params decides placement for normal loads.
    #[serde(skip)]
    pub n_cpu_moe: Option<u32>,
    /// Fitted at load time from llama-fit-params; not accepted from config.
    #[serde(skip)]
    pub override_tensor: Option<String>,
    /// Legacy/internal only; normal loads probe first and launch fitted args.
    #[serde(skip)]
    pub fit_target: Option<String>,
    /// Optional per-device fit margin in MiB for llama.cpp `--fit-target`.
    /// When unset, the router derives margins from the global GPU caps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_target_margin_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub mlock: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub no_mmap: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_slots: Option<u32>,
    /// GPUs one replica of this model occupies. Backends whose tensor-parallel
    /// width is fixed by the hardware — a Radiance or vLLM server spanning the
    /// whole box — cannot run more concurrent replicas than there are eligible
    /// GPUs per replica. Declaring the width lets the router refuse a doomed
    /// scale-out *before* it spawns, instead of letting the launcher exit and
    /// surfacing as a failed health check. It never reaches the child argv.
    /// Unset infers nothing and keeps the previous behaviour.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replica_gpus: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_type_k: Option<CacheType>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_type_v: Option<CacheType>,

    /// `--split-mode {none|layer|row|tensor}`. When unset, llama.cpp chooses
    /// its default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_mode: Option<SplitMode>,
    /// `--main-gpu N`. Only meaningful for split modes that need a primary GPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main_gpu: Option<u32>,
    /// `--tensor-split A,B,...`. User-configured values are persisted; fitted
    /// runtime values are applied to a cloned load config and are not written
    /// back to models.json.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_split: Option<String>,

    /// `--threads N`. Number of CPU threads llama-server uses for generation.
    /// llama.cpp's default is `-1` (auto).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<i32>,
    /// `--cache-ram N` (MiB). Maximum cache size. llama.cpp defaults to 8192;
    /// `-1` = no limit, `0` = disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_ram_mib: Option<i32>,
    /// `--reasoning-format`. Controls how thought tags are returned in the
    /// OpenAI response body.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_format: Option<ReasoningFormat>,
    /// `--reasoning-budget N`. `-1` = unrestricted, `0` = immediate end,
    /// `N>0` = token budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_budget: Option<i32>,
    /// `--chat-template-kwargs STRING`. Raw JSON object passed verbatim to
    /// llama.cpp's Jinja chat template (template-family-specific keys like
    /// `enable_thinking`, `reasoning_effort`, `preserve_thinking`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<String>,

    // ===== Speculative decoding =====
    // A model can reference another model by id as its draft. The argv
    // builder pulls the draft's `model_path` and `cache_type_{k,v}` to emit
    // `-md / -ctkd / -ctvd`. Placement stays router-owned. Spec-decode policy
    // (how hard this model drives the draft) lives here: `draft_max`,
    // `draft_min`, `draft_p_min`, `ctx_checkpoints`, and
    // `checkpoint_min_step`. MTP speculative decoding uses the target model's
    // own draft heads and is controlled by `mtp_tokens`.
    /// Fitted at load time from the router's chosen GPU subset. Manual target
    /// device selection is ignored at the config/API boundary.
    #[serde(skip)]
    pub device: Option<String>,

    /// ID of another model to use as a speculative-decoding draft.
    /// Presence enables spec-decode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model_id: Option<String>,

    /// `--spec-type draft-mtp` + `--spec-draft-n-max N`. Embedded MTP draft
    /// tokens for models with MTP heads. `None` / `0` disables MTP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_tokens: Option<u32>,

    /// `--spec-draft-n-max N`. Max external draft tokens per step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_max: Option<u32>,
    /// `--spec-draft-n-min N`. Min draft tokens before submitting to target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_min: Option<u32>,
    /// `--spec-draft-p-min P`. Probability floor for greedy draft sampling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_p_min: Option<f32>,
    /// `--ctx-checkpoints N`. Context-state snapshot slots. Required > 0
    /// for hybrid-recurrent targets (Qwen3.5 dense) so partial-draft
    /// rollback works via snapshot/restore instead of seq_rm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx_checkpoints: Option<u32>,
    /// `--checkpoint-min-step N`. Minimum spacing between checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_min_step: Option<u32>,
    /// Deprecated persisted field for the old checkpoint cadence flag. Kept
    /// only so older configs deserialize; it is not emitted as structured argv.
    #[serde(default, skip_serializing)]
    pub checkpoint_every_n_tokens: Option<i32>,

    #[serde(skip)]
    pub state: ModelState,
    #[serde(skip)]
    pub pid: Option<i32>,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub estimated_vram: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_used: Option<f64>,
    /// Rich GGUF metadata snapshot stored at model-creation time.
    /// Populated by the dashboard's 2-step "Add model" flow; absent for
    /// models added before this field existed or via the API without it.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_slim_gguf_meta"
    )]
    pub gguf_meta: Option<crate::vram::estimator::GgufMeta>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            profile: None,
            weights_format: WeightsFormat::default(),
            strata: None,
            binary_preset: None,
            binary: PathBuf::new(),
            model_path: PathBuf::new(),
            mmproj_path: None,
            extra_args: Vec::new(),
            context: 4096,
            temperature: default_temperature(),
            request_idle_timeout_secs: None,
            top_p: default_top_p(),
            top_k: default_top_k(),
            min_p: default_min_p(),
            presence_penalty: default_presence_penalty(),
            repeat_penalty: default_repeat_penalty(),
            flash_attn: false,
            cpu_only: false,
            igpu_only: false,
            n_gpu_layers: None,
            n_cpu_moe: None,
            override_tensor: None,
            fit_target: None,
            fit_target_margin_mib: None,
            mlock: false,
            no_mmap: false,
            parallel_slots: None,
            replica_gpus: None,
            cache_type_k: None,
            cache_type_v: None,
            split_mode: None,
            main_gpu: None,
            tensor_split: None,
            threads: None,
            cache_ram_mib: None,
            reasoning_format: None,
            reasoning_budget: None,
            chat_template_kwargs: None,
            device: None,
            draft_model_id: None,
            mtp_tokens: None,
            draft_max: None,
            draft_min: None,
            draft_p_min: None,
            ctx_checkpoints: None,
            checkpoint_min_step: None,
            checkpoint_every_n_tokens: None,
            state: ModelState::default(),
            pid: None,
            estimated_vram: 0,
            last_used: None,
            gguf_meta: None,
        }
    }
}

/// Validation error returned when adding/updating a model config.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("model id cannot be empty")]
    EmptyModelId,
    #[error("invalid model placement: {0}")]
    InvalidPlacement(String),
    #[error("model references draft '{id}', but no model with that id exists")]
    DraftNotFound { id: String },
    #[error("model cannot reference itself as a draft")]
    DraftSelfReference,
}

fn dir_size_bytes(path: &std::path::Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if !meta.is_dir() {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    saturating_sum_bytes(
        entries
            .filter_map(Result::ok)
            .filter_map(|e| e.metadata().ok())
            .filter(|m| m.is_file())
            .map(|m| m.len()),
    )
}

fn saturating_sum_bytes(lengths: impl IntoIterator<Item = u64>) -> u64 {
    lengths.into_iter().fold(0u64, u64::saturating_add)
}

impl ModelConfig {
    pub fn media_independent(&self) -> bool {
        self.cpu_only || (self.weights_format == WeightsFormat::Gguf && self.igpu_only)
    }

    pub fn validate_placement(&self) -> Result<(), ConfigError> {
        if let Some(strata) = &self.strata {
            if self.weights_format != WeightsFormat::Gguf
                || self.cpu_only
                || self.igpu_only
                || self.draft_model_id.is_some()
                || strata.vram_mib == 0
                || strata.vram_mib > u64::MAX / (1024 * 1024)
                || strata.config.as_os_str().is_empty()
            {
                return Err(ConfigError::InvalidPlacement(
                    "Strata requires GGUF, a native config and nonzero measured VRAM; placement and drafting belong in that config".into(),
                ));
            }
        }
        if self.igpu_only {
            if self.cpu_only || self.weights_format != WeightsFormat::Gguf {
                return Err(ConfigError::InvalidPlacement(
                    "iGPU-only requires GGUF and cannot also be CPU-only".into(),
                ));
            }
            if self.draft_model_id.is_some() || self.mtp_tokens.unwrap_or(0) > 0 {
                return Err(ConfigError::InvalidPlacement(
                    "iGPU-only does not support speculative decoding".into(),
                ));
            }
            let placement_flags = [
                "--device",
                "-dev",
                "--gpu-layers",
                "--n-gpu-layers",
                "-ngl",
                "--split-mode",
                "-sm",
                "--main-gpu",
                "-mg",
                "--tensor-split",
                "-ts",
                "--override-tensor",
                "-ot",
                "--cpu-moe",
                "--n-cpu-moe",
                "--spec-draft-device",
                "-devd",
                "--spec-draft-ngl",
                "-ngld",
                "--gpu-layers-draft",
                "--n-gpu-layers-draft",
            ];
            if self
                .extra_args
                .iter()
                .any(|arg| placement_flags.contains(&arg.split('=').next().unwrap_or("")))
            {
                return Err(ConfigError::InvalidPlacement(
                    "iGPU-only placement is router-owned; remove raw GPU placement flags".into(),
                ));
            }
        }
        if self.replica_gpus == Some(0) {
            return Err(ConfigError::InvalidPlacement(
                "replica_gpus must be at least 1; omit it to declare no replica width".into(),
            ));
        }
        Ok(())
    }

    /// On-disk model size in bytes for UI ordering/labels. GGUF prefers the
    /// stored metadata snapshot and falls back to reading the file headers;
    /// safetensors sums regular files in the configured model directory.
    pub fn file_size_bytes(&self) -> u64 {
        match self.weights_format {
            WeightsFormat::Gguf => self
                .gguf_meta
                .as_ref()
                .map(|meta| meta.file_size)
                .or_else(|| {
                    crate::vram::estimator::GgufMeta::read(&self.model_path)
                        .ok()
                        .map(|meta| meta.file_size)
                })
                .unwrap_or(0),
            WeightsFormat::Safetensors => dir_size_bytes(&self.model_path),
            WeightsFormat::Radiance => std::fs::metadata(&self.model_path)
                .map(|meta| meta.len())
                .unwrap_or(0),
        }
    }

    /// One-shot migration of raw `extra_args` into the structured fields
    /// added after the fact. Called once per model at orchestrator startup;
    /// returns `true` if anything was moved so the caller can mark the
    /// store dirty.
    ///
    /// The strategy is token-pair: scan flag-value pairs and copy recognized
    /// values into structured fields without editing `extra_args`. Raw extra
    /// args are user-owned and still get appended at launch.
    pub fn migrate_extra_args(&mut self) -> bool {
        let mut changed = false;
        let args = self.extra_args.clone();
        let has_mtp_spec_type = args
            .windows(2)
            .any(|w| w[0] == "--spec-type" && w[1] == "draft-mtp")
            || args.iter().any(|a| a == "--spec-type=draft-mtp");
        let mut i = 0;
        while i < args.len() {
            let flag = args[i].as_str();
            let next = args.get(i + 1);
            let mut consumed = 0;

            match (flag, next) {
                ("--threads" | "-t", Some(v)) => {
                    if let Ok(n) = v.parse::<i32>() {
                        if self.threads.is_none() {
                            self.threads = Some(n);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--cache-ram" | "-cram", Some(v)) => {
                    if let Ok(n) = v.parse::<i32>() {
                        if self.cache_ram_mib.is_none() {
                            self.cache_ram_mib = Some(n);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--reasoning-format", Some(v)) => {
                    if let Some(rf) = ReasoningFormat::from_cli(v) {
                        if self.reasoning_format.is_none() {
                            self.reasoning_format = Some(rf);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--reasoning-budget", Some(v)) => {
                    if let Ok(n) = v.parse::<i32>() {
                        if self.reasoning_budget.is_none() {
                            self.reasoning_budget = Some(n);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--presence-penalty", Some(v)) => {
                    if let Ok(f) = v.parse::<f32>() {
                        if (self.presence_penalty - f).abs() > f32::EPSILON {
                            self.presence_penalty = f;
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--repeat-penalty", Some(v)) => {
                    if let Ok(f) = v.parse::<f32>() {
                        if (self.repeat_penalty - f).abs() > f32::EPSILON {
                            self.repeat_penalty = f;
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--chat-template-kwargs", Some(v)) => {
                    if self.chat_template_kwargs.is_none() {
                        self.chat_template_kwargs = Some(v.clone());
                        changed = true;
                    }
                    consumed = 2;
                }
                ("--mmproj" | "-mm", Some(v)) => {
                    if self.mmproj_path.is_none() {
                        self.mmproj_path = Some(PathBuf::from(v));
                        changed = true;
                    }
                    consumed = 2;
                }
                // Speculative decoding policy flags. The draft *path*
                // flags (`-md`, `-ngld`, `-devd`, `-ctkd`, `-ctvd`)
                // are intentionally left alone — they reference a draft
                // model that now has to be a first-class entry in
                // models.json, and we can't synthesise that from a path.
                ("--spec-type", Some(v)) => {
                    if v == "draft-mtp" && self.draft_model_id.is_none() {
                        consumed = 2;
                    }
                }
                _ if flag == "--spec-type=draft-mtp" && self.draft_model_id.is_none() => {
                    consumed = 1;
                }
                ("--spec-draft-n-max", Some(v)) => {
                    if let Ok(n) = v.parse::<u32>() {
                        if has_mtp_spec_type && self.draft_model_id.is_none() {
                            if self.mtp_tokens.is_none() {
                                self.mtp_tokens = Some(n);
                                changed = true;
                            }
                        } else if self.draft_max.is_none() {
                            self.draft_max = Some(n);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--draft-max" | "--draft" | "--draft-n", Some(v)) => {
                    if let Ok(n) = v.parse::<u32>() {
                        if self.draft_max.is_none() {
                            self.draft_max = Some(n);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--spec-draft-n-min" | "--draft-min" | "--draft-n-min", Some(v)) => {
                    if let Ok(n) = v.parse::<u32>() {
                        if self.draft_min.is_none() {
                            self.draft_min = Some(n);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--spec-draft-p-min" | "--draft-p-min", Some(v)) => {
                    if let Ok(f) = v.parse::<f32>() {
                        if self.draft_p_min.is_none() {
                            self.draft_p_min = Some(f);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--ctx-checkpoints" | "-ctxcp" | "--swa-checkpoints", Some(v)) => {
                    if let Ok(n) = v.parse::<u32>() {
                        if self.ctx_checkpoints.is_none() {
                            self.ctx_checkpoints = Some(n);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--checkpoint-min-step" | "-cms", Some(v)) => {
                    if let Ok(n) = v.parse::<u32>() {
                        if self.checkpoint_min_step.is_none() {
                            self.checkpoint_min_step = Some(n);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                ("--checkpoint-every-n-tokens" | "-cpent", Some(v)) => {
                    if let Ok(n) = v.parse::<i32>() {
                        if self.checkpoint_every_n_tokens.is_none() {
                            self.checkpoint_every_n_tokens = Some(n);
                            changed = true;
                        }
                        consumed = 2;
                    }
                }
                _ => {}
            }

            if consumed == 0 {
                i += 1;
            } else {
                i += consumed;
            }
        }
        if has_mtp_spec_type && self.draft_model_id.is_none() && self.mtp_tokens.is_none() {
            self.mtp_tokens = Some(3);
            changed = true;
        }
        changed
    }
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
