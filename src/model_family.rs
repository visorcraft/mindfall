//! Model-family registry and serving-contract loader (S1).
//!
//! The registry owns architecture recognition and family-level request semantics.
//! Muse chat rendering matches TriPi `tripi_chat_render` for `muse-glimmer`.

use std::path::Path;

use crate::error::{MindfallError, Result};
use crate::kv_economics::MongrelKvScope;

/// Control-span stop sequence that every Approach 1 turn must keep.
pub const MEM_QUERY_STOP: &str = "</mem_query>";

/// Bolt inline `/v1/completions` stop list, preserved byte-for-byte.
pub const BOLT_INLINE_COMPLETIONS_STOP: [&str; 4] =
    ["</mem_query>", "<turn|>", "<eos>", "<|im_end|>"];

/// Muse Glimmer 1.5 30B decoder depth.
pub const MUSE_N_LAYERS: u16 = 52;
/// Muse Glimmer grouped-query KV head count.
pub const MUSE_N_KV_HEADS: u16 = 2;
/// Muse Glimmer attention head dimension.
pub const MUSE_HEAD_DIM: u16 = 128;
/// Muse Glimmer global NoPE layers: `layer % 4 == 3` across 52 layers.
pub const MUSE_GLOBAL_LAYER_IDS: [u16; 13] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51];
/// MongrelKV `generic_global` wire scope used by Muse global NoPE pages.
pub const MUSE_MONGREL_KV_SCOPE_ID: u8 = 8;

/// Default Muse Glimmer system preamble used by TriPi when thinking is off.
pub const MUSE_DEFAULT_SYSTEM_PREAMBLE: &str = "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.";

/// Muse recipient policy block appended to the system turn.
pub const MUSE_RECIPIENT_POLICY: &str = "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".";

/// Supported Mindfall model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFamily {
    /// Bolt E4B (`gemma4`), the unchanged default edge model.
    Bolt,
    /// Cascade 3 (`nemotron_h`, `nemotron_h_moe`).
    Cascade3,
    /// Qwen4 (`qwen4exp`, HF `qwen4_moe`).
    Qwen4,
    /// Muse Glimmer 1.5 30B (`muse-glimmer`).
    Muse,
}

impl ModelFamily {
    /// Resolve a family from a `/health` (or serving-contract) `arch` string.
    ///
    /// Fails closed on any unknown architecture: there is no fall-through to the
    /// Gemma-4 inline continuation path.
    pub fn from_arch(arch: &str) -> Result<Self> {
        let normalized = arch.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "gemma4" => Ok(ModelFamily::Bolt),
            "nemotron_h" | "nemotron_h_moe" => Ok(ModelFamily::Cascade3),
            "qwen4exp" | "qwen4_moe" => Ok(ModelFamily::Qwen4),
            "muse-glimmer" | "muse_glimmer" => Ok(ModelFamily::Muse),
            "qwen4" => Err(MindfallError::Validation(
                "arch 'qwen4' is not a recognized Mindfall arch string; the Qwen4 backbone arch is 'qwen4exp' (or HF 'qwen4_moe')"
                    .to_string(),
            )),
            other => Err(MindfallError::Validation(format!(
                "unknown architecture '{other}'; failing closed (no Gemma-4 inline continuation fall-through)"
            ))),
        }
    }

    /// Resolve a family from a served model name or GGUF filename.
    ///
    /// Muse Glimmer identifiers are accepted. Unknown names fail closed.
    pub fn from_model_name(name: &str) -> Result<Self> {
        let normalized = normalize_model_ident(name);
        if normalized.contains("muse-glimmer") || normalized.contains("museglimmer") {
            return Ok(ModelFamily::Muse);
        }
        Err(MindfallError::Validation(format!(
            "unknown model name '{}'; failing closed",
            name.trim()
        )))
    }

    /// Resolve a family from GGUF `general.architecture` and optional `general.name`.
    ///
    /// Architecture is authoritative. When both fields resolve, they must agree.
    /// Missing or unknown metadata fails closed.
    pub fn from_gguf_metadata(architecture: Option<&str>, name: Option<&str>) -> Result<Self> {
        match (
            architecture.map(str::trim).filter(|s| !s.is_empty()),
            name.map(str::trim).filter(|s| !s.is_empty()),
        ) {
            (Some(arch), Some(model_name)) => {
                let family = Self::from_arch(arch)?;
                if let Ok(named) = Self::from_model_name(model_name) {
                    if named != family {
                        return Err(MindfallError::Validation(format!(
                            "GGUF architecture '{arch}' maps to family '{}' but general.name '{model_name}' maps to '{}'",
                            family.as_str(),
                            named.as_str()
                        )));
                    }
                }
                Ok(family)
            }
            (Some(arch), None) => Self::from_arch(arch),
            (None, Some(model_name)) => Self::from_model_name(model_name),
            (None, None) => Err(MindfallError::Validation(
                "GGUF metadata is missing general.architecture and general.name; failing closed"
                    .into(),
            )),
        }
    }

    /// Resolve a family from the serving-contract `family` field.
    pub fn from_contract_family(family: &str) -> Result<Self> {
        match family.trim() {
            "bolt" => Ok(ModelFamily::Bolt),
            "cascade3" => Ok(ModelFamily::Cascade3),
            "qwen4" => Ok(ModelFamily::Qwen4),
            "muse" => Ok(ModelFamily::Muse),
            other => Err(MindfallError::Validation(format!(
                "unknown family-contract family '{other}' (expected bolt, cascade3, qwen4, or muse)"
            ))),
        }
    }

    /// Stable family label used by the serving contract.
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelFamily::Bolt => "bolt",
            ModelFamily::Cascade3 => "cascade3",
            ModelFamily::Qwen4 => "qwen4",
            ModelFamily::Muse => "muse",
        }
    }

    /// Arch strings owned by this family.
    pub fn arch_strings(&self) -> &'static [&'static str] {
        match self {
            ModelFamily::Bolt => &["gemma4"],
            ModelFamily::Cascade3 => &["nemotron_h", "nemotron_h_moe"],
            ModelFamily::Qwen4 => &["qwen4exp", "qwen4_moe"],
            ModelFamily::Muse => &["muse-glimmer", "muse_glimmer"],
        }
    }

    /// Whether a turn on this family requires `--family-contract`.
    pub fn requires_family_contract(&self) -> bool {
        matches!(self, ModelFamily::Cascade3 | ModelFamily::Qwen4)
    }

    /// Whether MongrelKV v1/v2 staging is permitted on this family.
    pub fn allows_mongrel_kv_staging(&self) -> bool {
        matches!(self, ModelFamily::Bolt | ModelFamily::Muse)
    }

    /// Family-owned MongrelKV scope, if the family uses a single canonical scope.
    pub fn mongrel_kv_scope(&self) -> Option<MongrelKvScope> {
        match self {
            ModelFamily::Muse => Some(MongrelKvScope::GenericGlobal),
            ModelFamily::Bolt | ModelFamily::Cascade3 | ModelFamily::Qwen4 => None,
        }
    }

    /// Canonical Muse global NoPE layer IDs (`layer % 4 == 3` over 52 layers).
    pub fn muse_global_layer_ids() -> &'static [u16] {
        &MUSE_GLOBAL_LAYER_IDS
    }

    /// Validate that a MongrelKV page matches this family's staging geometry.
    pub fn validate_mongrel_kv_page(
        &self,
        scope: MongrelKvScope,
        n_kv_heads: u16,
        layer_ids: &[u16],
        head_dims: &[u16],
    ) -> Result<()> {
        match self {
            ModelFamily::Muse => {
                if scope != MongrelKvScope::GenericGlobal {
                    return Err(MindfallError::Validation(format!(
                        "Muse MongrelKV pages require scope_id={MUSE_MONGREL_KV_SCOPE_ID} (generic_global); got '{}'",
                        scope.as_str()
                    )));
                }
                if n_kv_heads != MUSE_N_KV_HEADS {
                    return Err(MindfallError::Validation(format!(
                        "Muse MongrelKV n_kv_heads must be {MUSE_N_KV_HEADS}; got {n_kv_heads}"
                    )));
                }
                if layer_ids != MUSE_GLOBAL_LAYER_IDS {
                    return Err(MindfallError::Validation(format!(
                        "Muse MongrelKV generic_global layers must be {:?}; got {layer_ids:?}",
                        MUSE_GLOBAL_LAYER_IDS
                    )));
                }
                if head_dims.len() != layer_ids.len()
                    || head_dims.iter().any(|&hd| hd != MUSE_HEAD_DIM)
                {
                    return Err(MindfallError::Validation(format!(
                        "Muse MongrelKV head_dim must be {MUSE_HEAD_DIM} on every global layer"
                    )));
                }
                Ok(())
            }
            ModelFamily::Bolt => Ok(()),
            ModelFamily::Cascade3 | ModelFamily::Qwen4 => Err(MindfallError::Validation(format!(
                "family '{}' does not stage MongrelKV pages",
                self.as_str()
            ))),
        }
    }

    /// Bolt chat stop list, preserved byte-for-byte.
    pub fn bolt_chat_stop_sequences() -> Vec<String> {
        vec![MEM_QUERY_STOP.to_string()]
    }

    /// Bolt inline `/v1/completions` stop list, preserved byte-for-byte.
    pub fn bolt_inline_completions_stop_sequences() -> Vec<String> {
        BOLT_INLINE_COMPLETIONS_STOP
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    }

    /// Muse chat stop list. Always includes `</mem_query>`.
    pub fn muse_chat_stop_sequences() -> Vec<String> {
        vec![
            MEM_QUERY_STOP.to_string(),
            "<|eot|>".to_string(),
            "<|end_of_text|>".to_string(),
        ]
    }

    /// Muse inline `/v1/completions` stop list.
    pub fn muse_inline_completions_stop_sequences() -> Vec<String> {
        Self::muse_chat_stop_sequences()
    }
}

fn normalize_model_ident(name: &str) -> String {
    name.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c == '_' || c == ' ' { '-' } else { c })
        .collect()
}

/// Render a Muse Glimmer chat prompt matching TriPi `tripi_chat_render`.
///
/// Mindfall serving keeps thinking off (`Reasoning strength: 8.`).
pub fn render_muse_chat_prompt(
    messages: &[(String, String)],
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> String {
    let mut out = String::new();
    out.push_str("<|begin_of_text|><|start|>system<|message|>");
    out.push_str(MUSE_DEFAULT_SYSTEM_PREAMBLE);
    let has_sys0 = messages
        .first()
        .is_some_and(|(role, _)| role == "system" || role == "developer");
    if has_sys0 {
        if let Some((_, content)) = messages.first() {
            if !content.is_empty() {
                out.push_str("\n\n");
                out.push_str(content);
            }
        }
    }
    if enable_thinking {
        out.push_str("\n\nReasoning strength: 512.");
    } else {
        out.push_str("\n\nReasoning strength: 8.");
    }
    out.push_str("\n\n");
    out.push_str(MUSE_RECIPIENT_POLICY);
    out.push_str("<|eot|>");
    let start = if has_sys0 { 1 } else { 0 };
    for (role, content) in messages.iter().skip(start) {
        if role == "assistant" {
            out.push_str("<|start|>assistant to=user<|message|>");
            out.push_str(content);
            out.push_str("<|eot|>");
        } else {
            out.push_str("<|start|>");
            out.push_str(role);
            out.push_str("<|message|>");
            out.push_str(content);
            out.push_str("<|eot|>");
        }
    }
    if add_generation_prompt {
        out.push_str("<|start|>assistant");
    }
    out
}

/// Render a Muse inline assistant continuation prompt for mid-turn `<mem_result>` injection.
pub fn render_muse_inline_prompt(
    base_messages: &[(String, String)],
    inline_assistant_turn: &str,
) -> String {
    let mut out = render_muse_chat_prompt(base_messages, true, false);
    out.push_str(inline_assistant_turn);
    out
}

/// One recorded prompt-matrix row of the serving contract.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct PromptMatrixEntry {
    /// Matrix row name (e.g. `user_thinking_off`).
    pub name: String,
    /// SHA-256 of the recorded rendered prompt bytes.
    pub sha256: String,
    /// Path of the recorded rendered UTF-8 bytes.
    pub utf8_path: String,
}

/// Recorded live TriPi serving contract for one family (`--family-contract`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct FamilyContract {
    /// Family label (`bolt`, `cascade3`, `qwen4`, `muse`).
    pub family: String,
    /// Served architecture string.
    pub arch: String,
    /// TriPi `VERSION` that recorded this contract.
    pub tripi_version: String,
    /// SHA-256 of the served GGUF bytes.
    pub gguf_sha256: String,
    /// SHA-256 of the census tokenizer.
    pub tokenizer_sha256: String,
    /// Recorded live renderer label.
    pub renderer: String,
    /// Whether the live renderer is Jinja-based.
    pub use_jinja: bool,
    /// Thinking flag recorded by the live path (must be `false`).
    pub enable_thinking: bool,
    /// Optional recorded reasoning effort (`"off"` only for `qwen4exp`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Recorded evidence/question separator sentinel.
    pub separator: String,
    /// Full GGUF SHA-256 model fingerprint.
    pub model_fingerprint: String,
    /// Census tokenizer SHA-256 fingerprint.
    pub tokenizer_fingerprint: String,
    /// Existing TriPi fast `model_fp`.
    pub tripi_model_fp: String,
    /// Measured hybrid page size; stays `0` until the census records it.
    pub max_hybrid_page_bytes: u64,
    /// Recorded live renderer digest.
    pub renderer_digest: String,
    /// Whether user content is copied verbatim by the live renderer.
    pub user_content_verbatim: bool,
    /// Tokenizer `add_special` policy.
    pub add_special: bool,
    /// Renderer `add_generation_prompt` policy.
    pub add_generation_prompt: bool,
    /// Optional recorded system prompt.
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// Recorded stop list (must include `</mem_query>`).
    pub stop: Vec<String>,
    /// Recorded thinking-off assistant prefix bytes.
    pub assistant_prefix_utf8: String,
    /// SHA-256 of `assistant_prefix_utf8`.
    pub assistant_prefix_sha256: String,
    /// SHA-256 of the recorded live `assistant_prefill` continuation bytes.
    pub continuation_sha256: String,
    /// Recorded prompt matrix.
    pub prompt_matrix: Vec<PromptMatrixEntry>,
}

impl FamilyContract {
    /// Load and validate a serving contract from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            MindfallError::Validation(format!(
                "family contract '{}' could not be read: {e}",
                path.display()
            ))
        })?;
        Self::from_json_str(&raw)
    }

    /// Parse and validate a serving contract from JSON text.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let contract: FamilyContract = serde_json::from_str(raw)
            .map_err(|e| MindfallError::Validation(format!("invalid family contract JSON: {e}")))?;
        contract.validate()?;
        Ok(contract)
    }

    /// Validate every fail-closed rule of the serving contract.
    pub fn validate(&self) -> Result<()> {
        let required: [(&str, &str); 14] = [
            ("family", &self.family),
            ("arch", &self.arch),
            ("tripi_version", &self.tripi_version),
            ("gguf_sha256", &self.gguf_sha256),
            ("tokenizer_sha256", &self.tokenizer_sha256),
            ("renderer", &self.renderer),
            ("separator", &self.separator),
            ("model_fingerprint", &self.model_fingerprint),
            ("tokenizer_fingerprint", &self.tokenizer_fingerprint),
            ("tripi_model_fp", &self.tripi_model_fp),
            ("renderer_digest", &self.renderer_digest),
            ("assistant_prefix_utf8", &self.assistant_prefix_utf8),
            ("assistant_prefix_sha256", &self.assistant_prefix_sha256),
            ("continuation_sha256", &self.continuation_sha256),
        ];
        for (field, value) in required {
            if value.trim().is_empty() {
                return Err(MindfallError::Validation(format!(
                    "family contract field '{field}' must be a non-empty string"
                )));
            }
        }

        if self.enable_thinking {
            return Err(MindfallError::Validation(
                "family contract field 'enable_thinking' must be false (thinking-off serving contract)"
                    .into(),
            ));
        }

        if self.separator == "\n\n" {
            return Err(MindfallError::Validation(
                "family contract separator \"\\n\\n\" is not legal: sanitize_evidence_body leaves blank lines unchanged"
                    .into(),
            ));
        }

        if self.stop.is_empty() {
            return Err(MindfallError::Validation(
                "family contract field 'stop' must be non-empty".into(),
            ));
        }
        if self.stop.iter().any(|s| s.is_empty()) {
            return Err(MindfallError::Validation(
                "family contract field 'stop' must not contain empty entries".into(),
            ));
        }
        if !self.stop.iter().any(|s| s == MEM_QUERY_STOP) {
            return Err(MindfallError::Validation(format!(
                "family contract field 'stop' must include '{MEM_QUERY_STOP}'"
            )));
        }

        if self.prompt_matrix.is_empty() {
            return Err(MindfallError::Validation(
                "family contract field 'prompt_matrix' must be non-empty".into(),
            ));
        }
        for entry in &self.prompt_matrix {
            for (field, value) in [
                ("name", &entry.name),
                ("sha256", &entry.sha256),
                ("utf8_path", &entry.utf8_path),
            ] {
                if value.trim().is_empty() {
                    return Err(MindfallError::Validation(format!(
                        "family contract prompt_matrix entry field '{field}' must be a non-empty string"
                    )));
                }
            }
        }

        let family = ModelFamily::from_contract_family(&self.family)?;
        let arch_family = ModelFamily::from_arch(&self.arch)?;
        if family != arch_family {
            return Err(MindfallError::Validation(format!(
                "family contract arch '{}' maps to family '{}' but family field is '{}'",
                self.arch,
                arch_family.as_str(),
                family.as_str()
            )));
        }

        if family == ModelFamily::Qwen4 {
            if let Some(effort) = self.reasoning_effort.as_deref() {
                if effort != "off" {
                    return Err(MindfallError::Validation(format!(
                        "family contract reasoning_effort must be \"off\" for qwen4exp (got '{effort}')"
                    )));
                }
            }
        }

        Ok(())
    }

    /// Family resolved from the contract `family` field.
    pub fn family(&self) -> Result<ModelFamily> {
        ModelFamily::from_contract_family(&self.family)
    }

    /// Served arch string.
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// Recorded live renderer digest.
    pub fn renderer_digest(&self) -> &str {
        &self.renderer_digest
    }

    /// Recorded stop list (starting point for Cascade 3 / Qwen4 chat stops).
    pub fn stop_sequences(&self) -> &[String] {
        &self.stop
    }

    /// Recorded reasoning effort, if any.
    pub fn reasoning_effort(&self) -> Option<&str> {
        self.reasoning_effort.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_contract_json(family: &str, arch: &str) -> String {
        serde_json::json!({
            "family": family,
            "arch": arch,
            "tripi_version": "1.16.2",
            "gguf_sha256": "gguf-sha",
            "tokenizer_sha256": "tok-sha",
            "renderer": "qwen4-builtin",
            "use_jinja": false,
            "enable_thinking": false,
            "reasoning_effort": null,
            "separator": "\u{241f}MINDFALL-SPLIT\u{241f}",
            "model_fingerprint": "model-fp",
            "tokenizer_fingerprint": "tokenizer-fp",
            "tripi_model_fp": "tripi-fast-fp",
            "max_hybrid_page_bytes": 0,
            "renderer_digest": "renderer-digest-1",
            "user_content_verbatim": true,
            "add_special": false,
            "add_generation_prompt": true,
            "system_prompt": null,
            "stop": ["</mem_query>", "<|im_end|>"],
            "assistant_prefix_utf8": "<|im_start|>assistant\n",
            "assistant_prefix_sha256": "prefix-sha",
            "continuation_sha256": "continuation-sha",
            "prompt_matrix": [
                {"name": "user_thinking_off", "sha256": "a", "utf8_path": "/tmp/a.txt"},
                {"name": "assistant_prefill", "sha256": "b", "utf8_path": "/tmp/b.txt"}
            ]
        })
        .to_string()
    }

    #[test]
    fn registry_recognizes_bolt_cascade_qwen4_and_muse_archs() {
        assert_eq!(ModelFamily::from_arch("gemma4").unwrap(), ModelFamily::Bolt);
        assert_eq!(
            ModelFamily::from_arch("nemotron_h").unwrap(),
            ModelFamily::Cascade3
        );
        assert_eq!(
            ModelFamily::from_arch("nemotron_h_moe").unwrap(),
            ModelFamily::Cascade3
        );
        assert_eq!(
            ModelFamily::from_arch("qwen4exp").unwrap(),
            ModelFamily::Qwen4
        );
        assert_eq!(
            ModelFamily::from_arch("qwen4_moe").unwrap(),
            ModelFamily::Qwen4
        );
        assert_eq!(
            ModelFamily::from_arch("muse-glimmer").unwrap(),
            ModelFamily::Muse
        );
        assert_eq!(
            ModelFamily::from_arch("muse_glimmer").unwrap(),
            ModelFamily::Muse
        );
        assert_eq!(
            ModelFamily::from_arch("  MUSE-GLIMMER  ").unwrap(),
            ModelFamily::Muse
        );
        assert!(!ModelFamily::Bolt.requires_family_contract());
        assert!(ModelFamily::Cascade3.requires_family_contract());
        assert!(ModelFamily::Qwen4.requires_family_contract());
        assert!(!ModelFamily::Muse.requires_family_contract());
        assert!(ModelFamily::Bolt.allows_mongrel_kv_staging());
        assert!(!ModelFamily::Cascade3.allows_mongrel_kv_staging());
        assert!(!ModelFamily::Qwen4.allows_mongrel_kv_staging());
        assert!(ModelFamily::Muse.allows_mongrel_kv_staging());
        assert_eq!(
            ModelFamily::Muse.mongrel_kv_scope(),
            Some(crate::kv_economics::MongrelKvScope::GenericGlobal)
        );
        assert_eq!(MUSE_MONGREL_KV_SCOPE_ID, 8);
        assert_eq!(ModelFamily::muse_global_layer_ids().len(), 13);
        assert_eq!(
            ModelFamily::muse_global_layer_ids(),
            &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]
        );
        for (i, &lid) in ModelFamily::muse_global_layer_ids().iter().enumerate() {
            assert_eq!(lid, (i as u16) * 4 + 3);
            assert!(lid < MUSE_N_LAYERS);
        }
    }

    #[test]
    fn registry_detects_muse_glimmer_model_names_and_gguf_metadata() {
        for name in [
            "Muse-Glimmer-1.5-30B",
            "muse-glimmer-1.5",
            "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "muse_glimmer",
            "Muse Glimmer 1.5 30B",
        ] {
            assert_eq!(
                ModelFamily::from_model_name(name).unwrap(),
                ModelFamily::Muse,
                "model name '{name}' must resolve to Muse"
            );
        }
        assert_eq!(
            ModelFamily::from_gguf_metadata(Some("muse-glimmer"), Some("Muse-Glimmer-1.5-30B"))
                .unwrap(),
            ModelFamily::Muse
        );
        assert_eq!(
            ModelFamily::from_gguf_metadata(Some("muse_glimmer"), None).unwrap(),
            ModelFamily::Muse
        );
        assert_eq!(
            ModelFamily::from_contract_family("muse").unwrap(),
            ModelFamily::Muse
        );
        assert_eq!(ModelFamily::Muse.as_str(), "muse");
        assert_eq!(
            ModelFamily::Muse.arch_strings(),
            &["muse-glimmer", "muse_glimmer"]
        );
    }

    #[test]
    fn muse_generic_global_page_geometry_is_accepted_and_mismatches_fail_closed() {
        let lids = ModelFamily::muse_global_layer_ids();
        let dims = vec![MUSE_HEAD_DIM; lids.len()];
        ModelFamily::Muse
            .validate_mongrel_kv_page(
                crate::kv_economics::MongrelKvScope::GenericGlobal,
                MUSE_N_KV_HEADS,
                lids,
                &dims,
            )
            .unwrap();
        assert!(ModelFamily::Muse
            .validate_mongrel_kv_page(
                crate::kv_economics::MongrelKvScope::Fa5To23GlobalOnly,
                MUSE_N_KV_HEADS,
                lids,
                &dims,
            )
            .is_err());
        assert!(ModelFamily::Muse
            .validate_mongrel_kv_page(
                crate::kv_economics::MongrelKvScope::GenericGlobal,
                4,
                lids,
                &dims,
            )
            .is_err());
        let mut bad_lids = lids.to_vec();
        bad_lids.pop();
        let bad_dims = vec![MUSE_HEAD_DIM; bad_lids.len()];
        assert!(ModelFamily::Muse
            .validate_mongrel_kv_page(
                crate::kv_economics::MongrelKvScope::GenericGlobal,
                MUSE_N_KV_HEADS,
                &bad_lids,
                &bad_dims,
            )
            .is_err());
        let wrong_dims = vec![256u16; lids.len()];
        assert!(ModelFamily::Muse
            .validate_mongrel_kv_page(
                crate::kv_economics::MongrelKvScope::GenericGlobal,
                MUSE_N_KV_HEADS,
                lids,
                &wrong_dims,
            )
            .is_err());
        assert!(ModelFamily::Cascade3
            .validate_mongrel_kv_page(
                crate::kv_economics::MongrelKvScope::GenericGlobal,
                MUSE_N_KV_HEADS,
                lids,
                &dims,
            )
            .is_err());
    }

    #[test]
    fn muse_chat_prompt_rendering_matches_tripi_thinking_off_tokens() {
        let rendered = render_muse_chat_prompt(
            &[("user".into(), "What is the timeout?".into())],
            true,
            false,
        );
        assert!(rendered.starts_with("<|begin_of_text|><|start|>system<|message|>"));
        assert!(rendered.contains(MUSE_DEFAULT_SYSTEM_PREAMBLE));
        assert!(rendered.contains("Reasoning strength: 8."));
        assert!(!rendered.contains("Reasoning strength: 512."));
        assert!(rendered.contains(MUSE_RECIPIENT_POLICY));
        assert!(rendered.contains("<|start|>user<|message|>What is the timeout?<|eot|>"));
        assert!(rendered.ends_with("<|start|>assistant"));
        assert!(!rendered.contains("<|im_start|>"));
        assert!(!rendered.contains("<|turn>"));

        let with_system = render_muse_chat_prompt(
            &[
                ("system".into(), "Answer briefly.".into()),
                ("user".into(), "Hi".into()),
                ("assistant".into(), "Hello.".into()),
                ("user".into(), "Again?".into()),
            ],
            true,
            false,
        );
        assert!(with_system.contains("Answer briefly."));
        assert!(with_system.contains("<|start|>assistant to=user<|message|>Hello.<|eot|>"));
        assert!(with_system.ends_with("<|start|>assistant"));

        let inline = render_muse_inline_prompt(
            &[("user".into(), "Need memory".into())],
            "partial<mem_result id=\"1\">fact</mem_result>",
        );
        assert!(inline.ends_with("<|start|>assistantpartial<mem_result id=\"1\">fact</mem_result>"));
        assert_eq!(
            ModelFamily::muse_chat_stop_sequences(),
            vec![
                "</mem_query>".to_string(),
                "<|eot|>".to_string(),
                "<|end_of_text|>".to_string()
            ]
        );
    }

    #[test]
    fn registry_rejects_qwen4_arch_string_and_unknown_archs() {
        let err = ModelFamily::from_arch("qwen4").unwrap_err();
        assert!(err.to_string().contains("qwen4exp"));
        for arch in [
            "",
            "unknown_arch",
            "gemma3n",
            "llama3",
            "qwen3",
            "muse",
            "glimmer",
            "supermuse",
        ] {
            assert!(
                ModelFamily::from_arch(arch).is_err(),
                "arch '{arch}' must fail closed"
            );
        }
        for name in ["", "unknown-model", "llama-3", "museum-guide", "qwen4"] {
            assert!(
                ModelFamily::from_model_name(name).is_err(),
                "model name '{name}' must fail closed"
            );
        }
        assert!(ModelFamily::from_gguf_metadata(Some("unknown_arch"), None).is_err());
        assert!(ModelFamily::from_gguf_metadata(None, None).is_err());
        assert!(
            ModelFamily::from_gguf_metadata(Some("gemma4"), Some("Muse-Glimmer-1.5-30B")).is_err()
        );
        assert!(ModelFamily::from_contract_family("muse-glimmer").is_err());
    }

    #[test]
    fn bolt_stop_lists_are_preserved_byte_for_byte() {
        assert_eq!(
            ModelFamily::bolt_chat_stop_sequences(),
            vec!["</mem_query>".to_string()]
        );
        assert_eq!(
            ModelFamily::bolt_inline_completions_stop_sequences(),
            vec![
                "</mem_query>".to_string(),
                "<turn|>".to_string(),
                "<eos>".to_string(),
                "<|im_end|>".to_string()
            ]
        );
    }

    #[test]
    fn contract_loads_and_validates_for_cascade_and_qwen4() {
        let cascade =
            FamilyContract::from_json_str(&valid_contract_json("cascade3", "nemotron_h_moe"))
                .unwrap();
        assert_eq!(cascade.family().unwrap(), ModelFamily::Cascade3);
        assert_eq!(cascade.arch(), "nemotron_h_moe");
        assert_eq!(cascade.renderer_digest(), "renderer-digest-1");
        assert_eq!(cascade.stop_sequences().len(), 2);
        assert!(cascade
            .stop_sequences()
            .contains(&MEM_QUERY_STOP.to_string()));

        let qwen =
            FamilyContract::from_json_str(&valid_contract_json("qwen4", "qwen4exp")).unwrap();
        assert_eq!(qwen.family().unwrap(), ModelFamily::Qwen4);
        assert_eq!(qwen.reasoning_effort(), None);

        let muse =
            FamilyContract::from_json_str(&valid_contract_json("muse", "muse-glimmer")).unwrap();
        assert_eq!(muse.family().unwrap(), ModelFamily::Muse);
        assert_eq!(muse.arch(), "muse-glimmer");
    }

    #[test]
    fn contract_rejects_blank_line_separator() {
        let mut v: serde_json::Value =
            serde_json::from_str(&valid_contract_json("cascade3", "nemotron_h_moe")).unwrap();
        v["separator"] = serde_json::json!("\n\n");
        let err = FamilyContract::from_json_str(&v.to_string()).unwrap_err();
        assert!(err.to_string().contains("separator"));
    }

    #[test]
    fn contract_rejects_empty_separator() {
        let mut v: serde_json::Value =
            serde_json::from_str(&valid_contract_json("qwen4", "qwen4exp")).unwrap();
        v["separator"] = serde_json::json!("   ");
        assert!(FamilyContract::from_json_str(&v.to_string()).is_err());
    }

    #[test]
    fn contract_rejects_enable_thinking_true() {
        let mut v: serde_json::Value =
            serde_json::from_str(&valid_contract_json("qwen4", "qwen4exp")).unwrap();
        v["enable_thinking"] = serde_json::json!(true);
        let err = FamilyContract::from_json_str(&v.to_string()).unwrap_err();
        assert!(err.to_string().contains("enable_thinking"));
    }

    #[test]
    fn contract_rejects_missing_required_fields() {
        for field in [
            "family",
            "arch",
            "tripi_version",
            "gguf_sha256",
            "tokenizer_sha256",
            "renderer",
            "separator",
            "model_fingerprint",
            "tokenizer_fingerprint",
            "tripi_model_fp",
            "renderer_digest",
            "assistant_prefix_utf8",
            "assistant_prefix_sha256",
            "continuation_sha256",
            "stop",
            "prompt_matrix",
        ] {
            let mut v: serde_json::Value =
                serde_json::from_str(&valid_contract_json("cascade3", "nemotron_h_moe")).unwrap();
            v.as_object_mut().unwrap().remove(field);
            assert!(
                FamilyContract::from_json_str(&v.to_string()).is_err(),
                "missing field '{field}' must be rejected"
            );
        }
        // Empty required string values fail closed too.
        let mut v: serde_json::Value =
            serde_json::from_str(&valid_contract_json("cascade3", "nemotron_h_moe")).unwrap();
        v["renderer_digest"] = serde_json::json!("");
        assert!(FamilyContract::from_json_str(&v.to_string()).is_err());
    }

    #[test]
    fn contract_rejects_stop_without_mem_query() {
        let mut v: serde_json::Value =
            serde_json::from_str(&valid_contract_json("cascade3", "nemotron_h_moe")).unwrap();
        v["stop"] = serde_json::json!(["<|im_end|>"]);
        let err = FamilyContract::from_json_str(&v.to_string()).unwrap_err();
        assert!(err.to_string().contains("</mem_query>"));

        v["stop"] = serde_json::json!([]);
        assert!(FamilyContract::from_json_str(&v.to_string()).is_err());
    }

    #[test]
    fn contract_rejects_arch_family_mismatch() {
        let err = FamilyContract::from_json_str(&valid_contract_json("cascade3", "qwen4exp"))
            .unwrap_err();
        assert!(err.to_string().contains("maps to family"));
        assert!(FamilyContract::from_json_str(&valid_contract_json("qwen4", "qwen4")).is_err());
    }

    #[test]
    fn contract_rejects_conflicting_qwen4_reasoning_effort() {
        let mut v: serde_json::Value =
            serde_json::from_str(&valid_contract_json("qwen4", "qwen4exp")).unwrap();
        v["reasoning_effort"] = serde_json::json!("high");
        let err = FamilyContract::from_json_str(&v.to_string()).unwrap_err();
        assert!(err.to_string().contains("reasoning_effort"));

        v["reasoning_effort"] = serde_json::json!("off");
        let ok = FamilyContract::from_json_str(&v.to_string()).unwrap();
        assert_eq!(ok.reasoning_effort(), Some("off"));
    }

    #[test]
    fn contract_load_fails_closed_on_missing_file() {
        let err = FamilyContract::load(Path::new("/nonexistent/family-contract.json")).unwrap_err();
        assert!(err.to_string().contains("could not be read"));
    }
}
