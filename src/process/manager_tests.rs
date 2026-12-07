use super::*;

#[test]
fn strata_launches_native_config_without_llama_fit_or_placement_flags() {
    let mut model = gguf_model();
    model.strata = Some(crate::config::StrataConfig {
        config: "/runtime/strata.json".into(),
        vram_mib: 23000,
        gpu: 1,
    });
    model.device = Some("CUDA1".into());
    model.fit_target = Some("1024".into());
    model.extra_args = vec!["--llama-only".into()];
    let args = build_command_args(&model, None, 9123);
    assert_eq!(last_flag_value(&args, &["--port"]).as_deref(), Some("9123"));
    assert_eq!(last_flag_value(&args, &["--gpu"]).as_deref(), Some("1"));
    assert_eq!(
        last_flag_value(&args, &["--config"]).as_deref(),
        Some("/runtime/strata.json")
    );
    assert!(!args
        .iter()
        .any(|arg| ["-m", "--fit", "--device", "--llama-only"].contains(&arg.as_str())));
    assert!(instance_uses_gpu(&model, &args));
}

#[tokio::test]
async fn health_waits_until_a_strata_engine_is_loaded() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        for loaded in [false, false, true] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buffer = [0; 2048];
            let received = socket.read(&mut buffer).await.unwrap();
            assert!(received > 0);
            let body = format!("{{\"status\":\"ok\",\"loaded\":{loaded}}}");
            socket
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
        }
    });
    let mut child = tokio::process::Command::new("sleep")
        .arg("10")
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    // Keep the sender live; closing it means cancellation in the real manager.
    let (sender, receiver) = tokio::sync::watch::channel(false);
    let mut cancel = receiver;
    wait_for_health_or_exit(&mut child, port, Duration::from_secs(5), &mut cancel)
        .await
        .unwrap();
    assert!(
        server.is_finished(),
        "an HTTP 200 with loaded=false must not admit work"
    );
    server.await.unwrap();
    child.kill().await.unwrap();
    drop(sender);
}
use crate::config::{CacheType, ReasoningFormat};
use tokio::sync::{oneshot, watch};

impl ProcessManager {
    fn reserve_test_pending(&mut self, model_id: &str, port: u16) {
        self.reserved_ports.insert(port);
        *self.pending_instances.entry(model_id.into()).or_insert(0) += 1;
    }
}

#[test]
fn parses_standard_kv_cache_line() {
    let line = "llama_kv_cache_init: size = 1024.00 MiB ( 32768 cells, 64 layers, 2/2 seqs), K (q8_0): 512.00 MiB, V (q8_0): 512.00 MiB";
    let mib = parse_kv_size_mib(line).unwrap();
    assert!((mib - 1024.0).abs() < 0.01, "got {mib}");
}

#[test]
fn parses_recurrent_state_line() {
    let line = "llama_memory_recurrent_init: size =   56.25 MiB (  8192 cells, 28 layers, 2 seqs), R (f16):   28.12 MiB, S (f16):   28.12 MiB";
    let mib = parse_kv_size_mib(line).unwrap();
    assert!((mib - 56.25).abs() < 0.01, "got {mib}");
}

#[test]
fn parses_proc_stat_state_after_command_name() {
    assert_eq!(
        parse_proc_stat_state("641841 (llama-server) Z 618741 641841 641841 0 -1 4228100"),
        Some('Z')
    );
    assert_eq!(
        parse_proc_stat_state("123 (name with spaces) S 1 2 3"),
        Some('S')
    );
}

#[test]
fn parses_swa_kv_cache_line() {
    let line = "llama_kv_cache_init: size =  128.50 MiB (  4096 cells, 32 layers, 2/2 seqs), K (q8_0):  64.25 MiB, V (q8_0):  64.25 MiB";
    assert!(parse_kv_size_mib(line).is_some());
}

#[test]
fn ignores_quant_progress_lines() {
    let line = "[ 100/ 291]          blk.0.attn_k.weight - [ 4096,  4096,    1,    1], type =    q8_0, size =   16.00 MiB";
    assert!(parse_kv_size_mib(line).is_none());
}

#[test]
fn ignores_model_buffer_lines() {
    let line = "llm_load_tensors:      VULKAN0 model buffer size =  8192.00 MiB";
    assert!(parse_kv_size_mib(line).is_none());
}

#[test]
fn ignores_unrelated_lines() {
    assert!(parse_kv_size_mib("llama_new_context_with_model: n_ctx = 262144").is_none());
    assert!(parse_kv_size_mib("srv  log: HTTP server is listening").is_none());
}

fn gguf_model() -> ModelConfig {
    ModelConfig {
        id: "m".into(),
        name: "M".into(),
        binary: PathBuf::from("/usr/local/bin/llama-server"),
        model_path: PathBuf::from("/models/m.gguf"),
        ..ModelConfig::default()
    }
}

#[test]
fn gguf_argv_shape() {
    let args = build_command_args(&gguf_model(), None, 9001);
    assert_eq!(
        args,
        vec![
            "-m",
            "/models/m.gguf",
            "-c",
            "4096",
            "--port",
            "9001",
            "--temp",
            "0.6",
            "--top-p",
            "0.95",
            "--top-k",
            "40",
            "--min-p",
            "0",
            "--presence-penalty",
            "0",
            "--repeat-penalty",
            "1",
            "--flash-attn",
            "off",
        ],
    );
}

#[test]
fn gguf_argv_includes_min_p_when_positive() {
    let mut m = gguf_model();
    m.min_p = 0.05;
    let args = build_command_args(&m, None, 9001);
    assert!(args.windows(2).any(|w| w == ["--min-p", "0.05"]));
}

#[test]
fn gguf_argv_explicitly_disables_min_p_when_zero() {
    let args = build_command_args(&gguf_model(), None, 9001);
    assert!(args.windows(2).any(|w| w == ["--min-p", "0"]));
}

#[test]
fn safetensors_argv_shape() {
    let mut m = gguf_model();
    m.weights_format = WeightsFormat::Safetensors;
    m.model_path = PathBuf::from("/models/m-safetensors");
    let args = build_command_args(&m, None, 9001);
    assert_eq!(
        args,
        vec![
            "--model",
            "/models/m-safetensors",
            "--port",
            "9001",
            "--max-model-len",
            "4096",
        ],
    );
}

#[test]
fn extra_args_appended_last_for_gguf_without_filtering() {
    let mut m = gguf_model();
    m.extra_args = vec![
        "--flash-attn".into(),
        "-ngl".into(),
        "99".into(),
        "--tensor-split=1,1".into(),
        "--custom".into(),
        "value".into(),
    ];
    let args = build_command_args(&m, None, 9001);
    assert_eq!(
        &args[args.len() - 6..],
        &[
            "--flash-attn",
            "-ngl",
            "99",
            "--tensor-split=1,1",
            "--custom",
            "value",
        ]
    );
}

#[test]
fn gguf_argv_emits_structured_llama_flags() {
    let mut m = gguf_model();
    m.flash_attn = true;
    m.n_gpu_layers = Some(99);
    m.mlock = true;
    m.no_mmap = true;
    m.parallel_slots = Some(4);
    m.cache_type_k = Some(CacheType::Q8_0);
    m.cache_type_v = Some(CacheType::Q8_0);
    let args = build_command_args(&m, None, 9001);
    let joined = args.join(" ");
    assert!(joined.contains("--flash-attn on"), "{joined}");
    assert!(joined.contains("-ngl 99"), "{joined}");
    assert!(joined.contains("--mlock"), "{joined}");
    assert!(joined.contains("--no-mmap"), "{joined}");
    assert!(joined.contains("--parallel 4"), "{joined}");
    assert!(joined.contains("--cache-type-k q8_0"), "{joined}");
    assert!(joined.contains("--cache-type-v q8_0"), "{joined}");
}

#[test]
fn gguf_argv_preserves_every_cache_type_for_target_and_draft() {
    for cache_type in CacheType::ALL {
        let mut model = gguf_model();
        model.cache_type_k = Some(cache_type);
        model.cache_type_v = Some(cache_type);
        let args = build_command_args(&model, None, 9001);
        assert_eq!(
            find_flag(&args, "--cache-type-k"),
            Some(cache_type.as_arg())
        );
        assert_eq!(
            find_flag(&args, "--cache-type-v"),
            Some(cache_type.as_arg())
        );

        let mut target = gguf_model();
        target.draft_model_id = Some(model.id.clone());
        let args = build_command_args(&target, Some(&model), 9001);
        assert_eq!(find_flag(&args, "-ctkd"), Some(cache_type.as_arg()));
        assert_eq!(find_flag(&args, "-ctvd"), Some(cache_type.as_arg()));
    }
}

#[test]
fn gguf_argv_emits_flash_attn_off_when_disabled() {
    let args = build_command_args(&gguf_model(), None, 9001);
    assert_eq!(
        args.windows(2)
            .find(|w| w[0] == "--flash-attn")
            .map(|w| w[1].as_str()),
        Some("off"),
    );
}

#[test]
fn gguf_argv_omits_other_structured_flags_when_unset() {
    let args = build_command_args(&gguf_model(), None, 9001);
    let joined = args.join(" ");
    assert!(!joined.contains("-ngl"));
    assert!(!joined.contains("--mlock"));
    assert!(!joined.contains("--no-mmap"));
    assert!(!joined.contains("--parallel"));
    assert!(!joined.contains("--cache-type-k"));
    assert!(!joined.contains("--cache-type-v"));
    assert!(!joined.contains("--split-mode"));
    assert!(!joined.contains("--main-gpu"));
    assert!(!joined.contains("--tensor-split"));
    assert!(!joined.contains("--device"));
}

#[test]
fn gguf_argv_emits_penalties_from_structured_fields() {
    let mut m = gguf_model();
    m.presence_penalty = 1.5;
    m.repeat_penalty = 1.1;
    let args = build_command_args(&m, None, 9001);
    let joined = args.join(" ");
    assert!(joined.contains("--presence-penalty 1.5"), "{joined}");
    assert!(joined.contains("--repeat-penalty 1.1"), "{joined}");
}

#[test]
fn gguf_argv_emits_threads_cache_ram_reasoning_when_set() {
    let mut m = gguf_model();
    m.threads = Some(16);
    m.cache_ram_mib = Some(0);
    m.reasoning_format = Some(ReasoningFormat::Deepseek);
    m.reasoning_budget = Some(0);
    m.chat_template_kwargs = Some(r#"{"enable_thinking":false}"#.into());
    let args = build_command_args(&m, None, 9001);
    let joined = args.join(" ");
    assert!(joined.contains("--threads 16"), "{joined}");
    assert!(joined.contains("--cache-ram 0"), "{joined}");
    assert!(joined.contains("--reasoning-format deepseek"), "{joined}");
    assert!(joined.contains("--reasoning-budget 0"), "{joined}");
    assert!(
        joined.contains(r#"--chat-template-kwargs {"enable_thinking":false}"#),
        "{joined}"
    );
}

#[test]
fn gguf_argv_omits_new_flags_when_unset() {
    let args = build_command_args(&gguf_model(), None, 9001);
    let joined = args.join(" ");
    assert!(!joined.contains("--threads"));
    assert!(!joined.contains("--cache-ram"));
    assert!(!joined.contains("--reasoning-format"));
    assert!(!joined.contains("--reasoning-budget"));
    assert!(!joined.contains("--chat-template-kwargs"));
}

#[test]
fn gguf_argv_reasoning_format_kebab_for_deepseek_legacy() {
    let mut m = gguf_model();
    m.reasoning_format = Some(ReasoningFormat::DeepseekLegacy);
    let args = build_command_args(&m, None, 9001);
    let joined = args.join(" ");
    assert!(
        joined.contains("--reasoning-format deepseek-legacy"),
        "{joined}"
    );
}

#[test]
fn gguf_argv_emits_manual_split_knobs() {
    let mut m = gguf_model();
    m.split_mode = Some(crate::config::SplitMode::Tensor);
    m.main_gpu = Some(2);
    m.tensor_split = Some("0.5,0.5,0".into());
    let args = build_command_args(&m, None, 9001);
    let j = args.join(" ");
    assert!(j.contains("--split-mode tensor"), "{j}");
    assert!(j.contains("--main-gpu 2"), "{j}");
    assert!(j.contains("--tensor-split 0.5,0.5,0"), "{j}");
}

#[test]
fn gguf_argv_emits_target_device_when_set() {
    let mut m = gguf_model();
    m.device = Some("Vulkan1,Vulkan2".into());
    let args = build_command_args(&m, None, 9001);
    assert_eq!(find_flag(&args, "--device"), Some("Vulkan1,Vulkan2"));
}

#[test]
fn gguf_argv_prefers_override_tensor_over_n_cpu_moe() {
    let mut m = gguf_model();
    m.n_cpu_moe = Some(23);
    m.override_tensor = Some(r"blk\.(0|2)\.ffn_.*_exps=CPU".into());
    let args = build_command_args(&m, None, 9001);
    assert_eq!(
        find_flag(&args, "--override-tensor"),
        Some(r"blk\.(0|2)\.ffn_.*_exps=CPU")
    );
    // Must NOT also emit --n-cpu-moe (would double-offload).
    assert!(!args.join(" ").contains("--n-cpu-moe"));
}

#[test]
fn gguf_argv_ignores_legacy_n_cpu_moe() {
    let mut m = gguf_model();
    m.n_cpu_moe = Some(13);
    assert_eq!(
        find_flag(&build_command_args(&m, None, 9001), "--n-cpu-moe"),
        None
    );
    m.n_cpu_moe = Some(0);
    assert!(!build_command_args(&m, None, 9001)
        .join(" ")
        .contains("--n-cpu-moe"));
    m.n_cpu_moe = None;
    assert!(!build_command_args(&m, None, 9001)
        .join(" ")
        .contains("--n-cpu-moe"));
}

#[test]
fn gguf_argv_emits_mmproj() {
    let mut m = gguf_model();
    m.mmproj_path = Some(PathBuf::from("/models/mmproj.gguf"));
    let args = build_command_args(&m, None, 9001);
    let j = args.join(" ");
    assert!(j.contains("--mmproj /models/mmproj.gguf"), "{j}");
}

#[test]
fn extra_args_can_override_fitted_args_when_user_asks_for_it() {
    let mut m = gguf_model();
    m.n_gpu_layers = Some(50);
    m.extra_args = vec!["-ngl".into(), "99".into()];
    let args = build_command_args(&m, None, 9001);
    let idx_first = args.iter().position(|a| a == "-ngl").unwrap();
    let idx_last = args.iter().rposition(|a| a == "-ngl").unwrap();
    assert_ne!(idx_first, idx_last);
    assert_eq!(args[idx_first + 1], "50");
    assert_eq!(args[idx_last + 1], "99");
}

#[test]
fn gpu_classification_uses_final_extra_args() {
    let mut m = gguf_model();
    m.n_gpu_layers = Some(50);
    m.extra_args = vec!["-ngl".into(), "0".into()];
    assert!(!instance_uses_gpu(&m, &build_command_args(&m, None, 9001)));

    let mut m = gguf_model();
    m.extra_args = vec!["-ngl".into(), "99".into()];
    assert!(instance_uses_gpu(&m, &build_command_args(&m, None, 9001)));

    let mut m = gguf_model();
    m.extra_args = vec!["--device=Vulkan0".into()];
    assert!(instance_uses_gpu(&m, &build_command_args(&m, None, 9001)));

    let mut m = gguf_model();
    m.weights_format = WeightsFormat::Safetensors;
    assert!(instance_uses_gpu(&m, &build_command_args(&m, None, 9001)));
}

#[test]
fn extra_args_can_override_router_fit_policy_when_user_asks_for_it() {
    let mut m = gguf_model();
    m.n_gpu_layers = Some(50);
    m.extra_args = vec!["--fit".into(), "on".into()];
    let args = build_command_args(&m, None, 9001);
    let idx_first = args.iter().position(|a| a == "--fit").unwrap();
    let idx_last = args.iter().rposition(|a| a == "--fit").unwrap();
    assert_ne!(idx_first, idx_last);
    assert_eq!(args[idx_first + 1], "off");
    assert_eq!(args[idx_last + 1], "on");
    assert_eq!(&args[args.len() - 2..], &["--fit", "on"]);
}

#[test]
fn extra_args_appended_last_for_safetensors() {
    let mut m = gguf_model();
    m.weights_format = WeightsFormat::Safetensors;
    m.extra_args = vec!["--tensor-parallel-size".into(), "2".into()];
    let args = build_command_args(&m, None, 9001);
    assert_eq!(&args[args.len() - 2..], &["--tensor-parallel-size", "2"]);
}

fn draft_model() -> ModelConfig {
    ModelConfig {
        id: "draft".into(),
        name: "D".into(),
        model_path: PathBuf::from("/models/draft.gguf"),
        context: 16384,
        n_gpu_layers: Some(99),
        device: Some("Vulkan1".into()),
        cache_type_k: Some(CacheType::Q8_0),
        cache_type_v: Some(CacheType::Q8_0),
        ..ModelConfig::default()
    }
}

fn find_flag<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

#[test]
fn spec_decode_argv_emits_full_draft_and_policy_flags() {
    let mut t = gguf_model();
    t.draft_model_id = Some("draft".into());
    t.draft_max = Some(16);
    t.draft_min = Some(1);
    t.draft_p_min = Some(0.75);
    t.ctx_checkpoints = Some(4);
    t.checkpoint_min_step = Some(0);
    let d = draft_model();
    let args = build_command_args(&t, Some(&d), 9001);
    assert_eq!(find_flag(&args, "-md"), Some("/models/draft.gguf"));
    assert_eq!(find_flag(&args, "-ngld"), Some("99"));
    assert_eq!(find_flag(&args, "-devd"), Some("Vulkan1"));
    assert_eq!(find_flag(&args, "-ctkd"), Some("q8_0"));
    assert_eq!(find_flag(&args, "-ctvd"), Some("q8_0"));
    assert_eq!(find_flag(&args, "--spec-draft-n-max"), Some("16"));
    assert_eq!(find_flag(&args, "--spec-draft-n-min"), Some("1"));
    assert_eq!(find_flag(&args, "--spec-draft-p-min"), Some("0.75"));
    assert_eq!(find_flag(&args, "--ctx-checkpoints"), Some("4"));
    assert_eq!(find_flag(&args, "--checkpoint-min-step"), Some("0"));
    assert_eq!(find_flag(&args, "--checkpoint-every-n-tokens"), None);
}

#[test]
fn spec_decode_argv_omitted_when_no_draft_resolved() {
    let mut t = gguf_model();
    t.draft_model_id = Some("missing".into());
    t.draft_max = Some(16);
    t.ctx_checkpoints = Some(4);
    let args = build_command_args(&t, None, 9001);
    let joined = args.join(" ");
    assert!(!joined.contains("-md"), "{joined}");
    assert!(!joined.contains("--spec-draft-n-max"), "{joined}");
    assert_eq!(find_flag(&args, "--ctx-checkpoints"), Some("4"));
}

#[test]
fn spec_decode_argv_omits_unset_policy_flags() {
    let mut t = gguf_model();
    t.draft_model_id = Some("draft".into());
    t.draft_max = Some(8);
    let args = build_command_args(&t, Some(&draft_model()), 9001);
    assert_eq!(find_flag(&args, "--spec-draft-n-max"), Some("8"));
    let joined = args.join(" ");
    assert!(!joined.contains("--spec-draft-n-min"), "{joined}");
    assert!(!joined.contains("--spec-draft-p-min"), "{joined}");
    assert!(!joined.contains("--ctx-checkpoints"), "{joined}");
    assert!(!joined.contains("--checkpoint-every-n-tokens"), "{joined}");
}

#[test]
fn gguf_argv_emits_fit_target_without_disabling_server_fit() {
    let mut m = gguf_model();
    m.device = Some("Vulkan0,Vulkan1".into());
    m.fit_target = Some("1024,2048".into());
    let args = build_command_args(&m, None, 9001);
    assert_eq!(find_flag(&args, "--device"), Some("Vulkan0,Vulkan1"));
    assert_eq!(find_flag(&args, "--fit-target"), Some("1024,2048"));
    assert_eq!(find_flag(&args, "--fit"), None);
}

#[test]
fn legacy_checkpoint_every_n_tokens_is_not_emitted_as_structured_arg() {
    let mut t = gguf_model();
    t.draft_model_id = Some("draft".into());
    t.checkpoint_every_n_tokens = Some(-1);
    let args = build_command_args(&t, Some(&draft_model()), 9001);
    assert_eq!(find_flag(&args, "--checkpoint-every-n-tokens"), None);
}

#[test]
fn spec_decode_argv_does_not_emit_removed_draft_context_flag() {
    let mut t = gguf_model();
    t.draft_model_id = Some("draft".into());
    let args = build_command_args(&t, Some(&draft_model()), 9001);
    let joined = args.join(" ");
    assert!(!joined.contains("-cd"), "{joined}");
}

#[test]
fn spec_decode_argv_skips_draft_device_flag_when_unset() {
    let mut d = draft_model();
    d.device = None;
    let mut t = gguf_model();
    t.draft_model_id = Some("draft".into());
    let args = build_command_args(&t, Some(&d), 9001);
    let joined = args.join(" ");
    assert!(!joined.contains("-devd"), "{joined}");
}

#[test]
fn mtp_argv_emits_spec_type_and_token_count() {
    let mut t = gguf_model();
    t.mtp_tokens = Some(4);
    t.device = Some("Vulkan0,Vulkan1".into());
    t.fit_target = Some("1024,2048".into());
    let args = build_command_args(&t, None, 9001);
    assert_eq!(find_flag(&args, "--device"), Some("Vulkan0,Vulkan1"));
    assert_eq!(find_flag(&args, "--fit-target"), Some("1024,2048"));
    assert_eq!(find_flag(&args, "--spec-type"), Some("draft-mtp"));
    assert_eq!(find_flag(&args, "--spec-draft-n-max"), Some("4"));
    assert_eq!(find_flag(&args, "--fit"), None);
}

#[test]
fn mtp_argv_omitted_when_zero() {
    let mut t = gguf_model();
    t.mtp_tokens = Some(0);
    let args = build_command_args(&t, None, 9001);
    let joined = args.join(" ");
    assert!(!joined.contains("--spec-type"), "{joined}");
    assert!(!joined.contains("--spec-draft-n-max"), "{joined}");
}

#[test]
fn mtp_argv_does_not_mix_with_external_draft() {
    let mut t = gguf_model();
    t.draft_model_id = Some("draft".into());
    t.draft_max = Some(8);
    t.mtp_tokens = Some(4);
    let args = build_command_args(&t, Some(&draft_model()), 9001);
    assert_eq!(find_flag(&args, "--spec-draft-n-max"), Some("8"));
    let joined = args.join(" ");
    assert!(!joined.contains("--spec-type draft-mtp"), "{joined}");
}

#[test]
fn pending_instances_count_toward_total() {
    let mut pm = ProcessManager::default();
    pm.register_existing_instance("m", 123, 9001);
    pm.reserve_test_pending("m", 9002);

    assert_eq!(pm.instance_count("m"), 1);
    assert_eq!(pm.total_instance_count("m"), 2);
}

#[test]
fn pending_pids_are_included_in_model_runtime_pid_lookup() {
    let mut pm = ProcessManager::default();
    let (cancel, _rx) = tokio::sync::watch::channel(false);
    pm.pending.insert(
        456,
        PendingInfo {
            port: 9002,
            model_id: "m".into(),
            cancel,
        },
    );
    pm.reserve_test_pending("m", 9002);
    pm.register_existing_instance("m", 123, 9001);

    let mut pids = pm.pids_for_model_runtime("m");
    pids.sort_unstable();
    assert_eq!(pids, vec![123, 456]);
    pm.pending.clear(); // Metadata-only fixture: 456 is not a process we own.
}

#[tokio::test]
async fn cancelled_pending_child_cannot_register_as_running() {
    let mut pm = ProcessManager::default();
    let mut command = tokio::process::Command::new("sleep");
    command.arg("60").kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    let child = command.spawn().unwrap();
    let pid = child.id().unwrap() as i32;
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let (_kv_tx, kv_bytes_rx) = oneshot::channel();
    let port = 19_001;

    pm.reserved_ports.insert(port);
    *pm.pending_instances.entry("m".into()).or_insert(0) += 1;
    pm.pending.insert(
        pid,
        PendingInfo {
            port,
            model_id: "m".into(),
            cancel: cancel_tx,
        },
    );
    let pending = PendingChild {
        pid,
        port,
        model_id: "m".into(),
        uses_gpu: true,
        media_independent: false,
        child,
        kv_bytes_rx,
        cancel_rx,
    };

    pm.stop(pid).await;
    assert_eq!(pm.total_instance_count("m"), 0);

    let mut pending = match pm.register(pending) {
        Ok(_) => panic!("cancelled pending child must not become a running instance"),
        Err(pending) => pending,
    };
    pending.terminate().await;

    assert_eq!(pm.instance_count("m"), 0);
    assert!(!pm.reserved_ports.contains(&port));
}

#[test]
fn acquire_any_instance_picks_idle_then_least_busy() {
    let mut pm = ProcessManager::default();
    pm.register_existing_instance("m", 123, 9001);
    pm.register_existing_instance("m", 124, 9002);

    let g1 = pm.acquire_any_instance("m").unwrap();
    assert_eq!(g1.port, 9001);

    let g2 = pm.acquire_any_instance("m").unwrap();
    assert_eq!(g2.port, 9002);

    let g3 = pm.acquire_any_instance("m").unwrap();
    assert_eq!(g3.port, 9001);

    let g4 = pm.acquire_any_instance("m").unwrap();
    assert_eq!(g4.port, 9002);

    drop((g1, g2, g3, g4));
}

#[test]
fn prefix_affinity_survives_idle_turns_but_yields_to_load_and_dead_instances() {
    let mut pm = ProcessManager::default();
    pm.register_existing_instance("m", 123, 9001);
    pm.register_existing_instance("m", 124, 9002);
    let first = pm.acquire_affine_instance("m", &[7]).unwrap();
    assert_eq!(first.port, 9001);
    let other = pm.acquire_affine_instance("m", &[8]).unwrap();
    assert_eq!(other.port, 9002);
    drop((first, other));
    assert_eq!(pm.acquire_affine_instance("m", &[8]).unwrap().port, 9002);
    let busy = pm.acquire_affine_instance("m", &[8]).unwrap();
    assert_eq!(pm.acquire_affine_instance("m", &[8]).unwrap().port, 9001);
    drop(busy);
    pm.remove_instance("m", 123);
    assert_eq!(pm.acquire_affine_instance("m", &[8]).unwrap().port, 9002);
}

#[test]
fn shared_goal_prefix_does_not_override_each_agents_longer_history() {
    let mut pm = ProcessManager::default();
    pm.register_existing_instance("m", 123, 9001);
    pm.register_existing_instance("m", 124, 9002);
    let first = pm.acquire_affine_instance("m", &[7, 70]).unwrap();
    let second = pm.acquire_affine_instance("m", &[7, 80]).unwrap();
    assert_eq!((first.port, second.port), (9001, 9002));
    drop((first, second));
    assert_eq!(
        pm.acquire_affine_instance("m", &[7, 70, 700]).unwrap().port,
        9001
    );
    assert_eq!(
        pm.acquire_affine_instance("m", &[7, 80, 800]).unwrap().port,
        9002
    );
}

#[test]
fn idle_instances_excludes_active_requests() {
    let mut pm = ProcessManager::default();
    pm.register_existing_instance("m", 123, 9001);
    pm.register_existing_instance("m", 124, 9002);

    let active = pm.acquire_idle_instance("m").unwrap();
    assert_eq!(active.pid, 123);
    assert_eq!(pm.idle_instances(), vec![("m".into(), 124, 9002)]);

    drop(active);
    assert_eq!(pm.idle_instances().len(), 2);
}

#[test]
fn retained_request_guard_keeps_exact_instance_active() {
    let mut pm = ProcessManager::default();
    pm.register_existing_instance("m", 123, 9001);

    let request = pm.acquire_idle_instance("m").unwrap();
    let background = request.retain();
    drop(request);

    assert!(pm.idle_instances().is_empty());
    assert_eq!(pm.model_runtimes()["m"].active, 1);
    drop(background);
    assert_eq!(pm.model_runtimes()["m"].active, 0);
}

#[test]
fn parses_backend_port_range() {
    assert_eq!(parse_port_range("9100-9200"), Some((9100, 9200)));
    assert_eq!(parse_port_range("9200-9100"), None);
    assert_eq!(parse_port_range("nope"), None);
}

#[test]
fn cpu_only_argv_disables_target_and_draft_offload() {
    let mut m = ModelConfig::default();
    m.cpu_only = true;
    m.extra_args = vec![
        "--device".into(),
        "SYCL0".into(),
        "--gpu-layers".into(),
        "999".into(),
    ];
    let args = build_command_args(&m, None, 9001);
    assert_eq!(
        last_flag_value(&args, &["--device"]).as_deref(),
        Some("none")
    );
    assert_eq!(
        last_flag_value(&args, &["--gpu-layers"]).as_deref(),
        Some("0")
    );
    assert_eq!(
        last_flag_value(&args, &["--spec-draft-device"]).as_deref(),
        Some("none")
    );
    assert_eq!(
        last_flag_value(&args, &["--spec-draft-ngl"]).as_deref(),
        Some("0")
    );
    assert!(!instance_uses_gpu(&m, &args));
}

#[test]
fn cpu_only_safetensors_uses_vllm_args_without_gpu_ownership() {
    let mut m = ModelConfig {
        weights_format: WeightsFormat::Safetensors,
        cpu_only: true,
        ..ModelConfig::default()
    };
    let args = build_command_args(&m, None, 9001);
    assert!(args.contains(&"--model".to_string()));
    assert!(!args.contains(&"--gpu-layers".to_string()));
    assert!(!instance_uses_gpu(&m, &args));
    m.cpu_only = false;
    assert!(instance_uses_gpu(&m, &args));
}

#[tokio::test]
async fn dropping_manager_kills_running_and_pending_worker_descendants() {
    use std::os::unix::fs::PermissionsExt;

    for register in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let script = tmp.path().join("backend");
        let worker_pid_file = tmp.path().join("worker.pid");
        std::fs::write(
            &script,
            format!(
                "#!/usr/bin/python3\nimport pathlib, subprocess, time\nworker = subprocess.Popen(['/bin/sleep', '300'])\npathlib.Path({:?}).write_text(str(worker.pid))\ntime.sleep(300)\n",
                worker_pid_file.to_string_lossy()
            ),
        ).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut model = gguf_model();
        model.binary = script;
        let mut manager = ProcessManager::default();
        let pending = manager.spawn_child(&model, None).unwrap();
        let leader = pending.pid;
        for _ in 0..100 {
            if worker_pid_file.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let worker: i32 = std::fs::read_to_string(&worker_pid_file)
            .unwrap()
            .parse()
            .unwrap();
        assert!(is_process_alive(leader) && is_process_alive(worker));
        let mut pending = Some(pending);
        if register {
            drop(
                manager
                    .register(pending.take().unwrap())
                    .unwrap_or_else(|_| panic!("register failed")),
            );
        }
        drop(manager);
        drop(pending);
        for _ in 0..100 {
            if !is_process_alive(leader) && !is_process_alive(worker) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !is_process_alive(leader),
            "backend leader survived manager shutdown"
        );
        assert!(
            !is_process_alive(worker),
            "GPU worker descendant survived manager shutdown"
        );
    }
}

#[tokio::test]
async fn dropping_manager_does_not_kill_external_backends() {
    let mut child = tokio::process::Command::new("sleep")
        .arg("60")
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let pid = child.id().unwrap() as i32;
    let mut manager = ProcessManager::default();
    manager.register_existing_instance("external", pid, 9001);
    drop(manager);
    assert!(is_process_alive(pid));
    child.kill().await.unwrap();
}

#[tokio::test]
async fn stop_kills_gpu_descendant_even_after_leader_exits() {
    let dir = tempfile::tempdir().unwrap();
    let child_path = dir.path().join("child");
    let mut command = tokio::process::Command::new("python3");
    command.args(["-c", "import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(300)']);open(sys.argv[1],'w').write(str(p.pid));time.sleep(300)"])
        .arg(&child_path).process_group(0).kill_on_drop(true);
    let child = command.spawn().unwrap();
    let pid = child.id().unwrap() as i32;
    for _ in 0..100 {
        if child_path.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let descendant: i32 = std::fs::read_to_string(&child_path)
        .unwrap()
        .parse()
        .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let mut pm = ProcessManager::default();
    pm.running.insert(
        pid,
        RunningChild {
            port: 19002,
            model_id: "m".into(),
            child,
        },
    );
    pm.stop(pid).await;
    for _ in 0..100 {
        if !is_process_alive(descendant) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        !is_process_alive(descendant),
        "GPU descendant survived model unload"
    );
}

#[test]
fn igpu_instances_are_tracked_for_resets_but_excluded_from_media_draining() {
    let mut pm = ProcessManager::default();
    for (name, pid, uses_gpu, independent) in [
        ("cpu", 1, false, true),
        ("igpu", 2, true, true),
        ("main", 3, true, false),
    ] {
        pm.instances.insert(
            name.into(),
            vec![InstanceInfo {
                pid,
                port: 1234,
                active: Arc::new(AtomicUsize::new(0)),
                background: Arc::new(AtomicUsize::new(0)),
                uses_gpu,
                media_independent: independent,
            }],
        );
    }
    let mut all = pm.gpu_instances();
    all.sort();
    assert_eq!(all, vec![("igpu".into(), 2), ("main".into(), 3)]);
    assert_eq!(pm.media_gpu_instances(), vec![("main".into(), 3)]);
}

#[test]
fn igpu_argv_enforces_the_resolved_device_and_requires_placement() {
    let mut m = ModelConfig::default();
    m.igpu_only = true;
    m.device = Some("Vulkan3".into());
    m.n_gpu_layers = Some(99);
    let args = build_command_args(&m, None, 9001);
    assert_eq!(
        last_flag_value(&args, &["--device"]).as_deref(),
        Some("Vulkan3")
    );
    assert_eq!(
        last_flag_value(&args, &["--gpu-layers"]).as_deref(),
        Some("99")
    );
    assert_eq!(last_flag_value(&args, &["--fit"]).as_deref(), Some("off"));
    assert!(instance_uses_gpu(&m, &args));
    m.device = None;
    assert!(matches!(
        ProcessManager::default().spawn_child(&m, None),
        Err(SpawnError::InvalidPlacement(_))
    ));
}

#[test]
fn background_metrics_keep_ownership_without_displacing_prefix_affinity() {
    let mut pm = ProcessManager::default();
    pm.register_existing_instance("m", 123, 9001);
    pm.register_existing_instance("m", 124, 9002);
    let request = pm.acquire_affine_instance("m", &[7]).unwrap();
    let metrics = request.retain();
    drop(request);
    assert!(
        pm.has_active_requests(),
        "background collection still protects ownership"
    );
    assert_eq!(pm.acquire_affine_instance("m", &[7]).unwrap().port, 9001);
    drop(metrics);
}

#[test]
fn context_checkpoints_apply_to_mtp_and_ordinary_generation() {
    for mtp in [None, Some(2)] {
        let mut model = gguf_model();
        model.mtp_tokens = mtp;
        model.ctx_checkpoints = Some(8);
        model.checkpoint_min_step = Some(1024);
        let args = build_command_args(&model, None, 9001);
        assert_eq!(find_flag(&args, "--ctx-checkpoints"), Some("8"));
        assert_eq!(find_flag(&args, "--checkpoint-min-step"), Some("1024"));
    }
}

#[test]
fn radiance_launch_preserves_native_flags_and_router_port() {
    let mut model = gguf_model();
    model.weights_format = WeightsFormat::Radiance;
    model.model_path = "/models/flash-next.rad".into();
    model.context = 400000;
    model.extra_args = vec![
        "--ngram-placement".into(),
        "disk".into(),
        "--kv-cache-dtype".into(),
        "fp8".into(),
        "--default-max-tokens".into(),
        "167936".into(),
        "--max-tokens-cap".into(),
        "167936".into(),
    ];
    let args = build_command_args(&model, None, 9123);
    assert_eq!(
        last_flag_value(&args, &["--model"]).as_deref(),
        Some("/models/flash-next.rad")
    );
    assert_eq!(last_flag_value(&args, &["--port"]).as_deref(), Some("9123"));
    assert_eq!(
        last_flag_value(&args, &["--max-model-len"]).as_deref(),
        Some("400000")
    );
    assert_eq!(
        last_flag_value(&args, &["--max-tokens-cap"]).as_deref(),
        Some("167936")
    );
    assert!(!args
        .iter()
        .any(|arg| ["-m", "-c", "--fit", "--cache-type-k"].contains(&arg.as_str())));
    assert!(instance_uses_gpu(&model, &args));
}
