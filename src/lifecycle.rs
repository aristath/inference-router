use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use askama::Template;
use axum::extract::{Query, State};
use axum::response::{Html, IntoResponse};
use axum::routing::{any, get, post, put};
use tracing::{error, info};

use crate::api::model_scan::{reconcile_models_folder, scan_models_folder};
use crate::api::proxy;
use crate::api::routes::*;
use crate::api::state::get_app_state;
use crate::config::{
    AppSettings, BinaryPreset, GpuTagOverride, JsonStore, ModelAlias, ModelConfig, ModelPerf,
};
use crate::orchestrator::{AppState, Orchestrator};
use crate::ui::templates::{
    sort_and_filter, DashboardFragmentTemplate, DashboardTemplate, EventDisplay, GpuDisplay,
    GpuTotals, ModelDisplay, ModelSort, SystemDisplay,
};

const DEFAULT_CONFIG_DIR: &str = "~/.config/inference-router";

pub struct AppConfig {
    pub port: u16,
    pub config_dir: PathBuf,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            port: 8080,
            config_dir: PathBuf::from(DEFAULT_CONFIG_DIR),
        }
    }
}

pub async fn run(config: AppConfig) -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    // Cap the router + all the llama.cpp instances it will spawn (they share
    // this service's cgroup) at total RAM minus the system reserve, before any
    // model can load. Best-effort; recomputed from detected RAM each start.
    crate::system::memcap::enforce_user_memory_cap(
        crate::system::memcap::configured_reserve_bytes(),
    );

    let expanded = shellexpand::tilde(&config.config_dir.to_string_lossy()).to_string();
    let config_dir = PathBuf::from(expanded);
    std::fs::create_dir_all(&config_dir)?;

    let models_store: Arc<JsonStore<Vec<ModelConfig>>> =
        Arc::new(JsonStore::try_new(config_dir.join("models.json"))?);
    let presets_store: Arc<JsonStore<Vec<BinaryPreset>>> =
        Arc::new(JsonStore::try_new(config_dir.join("presets.json"))?);
    let aliases_store: Arc<JsonStore<Vec<ModelAlias>>> =
        Arc::new(JsonStore::try_new(config_dir.join("aliases.json"))?);
    let settings_path = config_dir.join("settings.json");
    let settings_exists = settings_path.exists();
    let settings_store: Arc<JsonStore<AppSettings>> = Arc::new(JsonStore::try_new(settings_path)?);
    if !settings_exists {
        settings_store.replace(AppSettings::from_env());
    }
    let gpu_tags_store: Arc<JsonStore<Vec<GpuTagOverride>>> =
        Arc::new(JsonStore::try_new(config_dir.join("gpus.json"))?);
    let perf_store: Arc<JsonStore<HashMap<String, ModelPerf>>> =
        Arc::new(JsonStore::try_new(config_dir.join("model_perf.json"))?);

    let orchestrator = Arc::new(Orchestrator::new_with_settings_store(
        models_store.clone(),
        presets_store.clone(),
        aliases_store.clone(),
        settings_store.clone(),
        gpu_tags_store.clone(),
        perf_store.clone(),
        config.port,
    ));

    let media_config: crate::orchestrator::media::MediaConfig =
        if config_dir.join("media.json").exists() {
            serde_json::from_slice(&std::fs::read(config_dir.join("media.json"))?)?
        } else {
            Default::default()
        };
    orchestrator
        .media
        .configure(media_config, config_dir.join("media-runtime"))
        .map_err(anyhow::Error::msg)?;
    if orchestrator
        .media
        .marker()
        .map_err(anyhow::Error::msg)?
        .exists()
    {
        // Take ownership before binding HTTP. New inference queues behind recovery.
        let exclusive = orchestrator.gpu_gate.media().await;
        let state = orchestrator.clone();
        tokio::spawn(async move {
            let _exclusive = exclusive;
            if let Err(error) = state.media.recover_locked(state.clone()).await {
                state.gpu_gate.set_error(Some(error.clone()));
                state.gpu_gate.set_phase("recovery_failed", None);
                error!(%error, "interrupted media recovery failed; inference remains blocked");
            }
        });
    }

    // Reconcile transient runtime state. Models and their replica pools are
    // started only in response to an explicit request for that model.
    let reconcile_orch = orchestrator.clone();
    let reconcile_handle = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(5));
        ticker.tick().await;
        reconcile_orch.reconcile().await;
        loop {
            ticker.tick().await;
            reconcile_orch.reconcile().await;
        }
    });

    // Self-heal watchdogs: recover instances wedged by a GPU engine reset
    // (which leaves the process alive + /health green but unable to decode).
    let watchdog_handle = tokio::spawn(orchestrator.clone().run_engine_reset_watchdog());
    let liveness_handle = tokio::spawn(orchestrator.clone().run_liveness_probe());

    let app_state: AppState = orchestrator.clone();

    let router = build_router(app_state);

    let bind_ip = std::env::var("INFERENCE_ROUTER_BIND")
        .ok()
        .and_then(|raw| raw.parse::<IpAddr>().ok())
        .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
    let addr = SocketAddr::from((bind_ip, config.port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!(%addr, "inference-router listening");

    let shutdown_media = orchestrator.media.clone();
    let server_result = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            shutdown_media.shutdown.cancel();
        })
        .await;

    // Stop reconcile AND wait for its task to actually finish so it drops its
    // Arc<Orchestrator> clone before we fall out of scope. Without the await
    // the abort is just scheduled and the Arc may linger past `run`'s return.
    reconcile_handle.abort();
    let _ = reconcile_handle.await;
    watchdog_handle.abort();
    let _ = watchdog_handle.await;
    liveness_handle.abort();
    let _ = liveness_handle.await;

    info!("orchestrator shutting down; killing any running inference servers");
    // `drop(orchestrator)` fires as we fall out of scope: Arc refcount → 0,
    // ProcessManager drops and kills each owned backend's entire process group,
    // including worker descendants; the child handles then reap their leaders.

    if let Err(e) = server_result {
        error!(error = %e, "server exited with error");
        return Err(anyhow::anyhow!(e));
    }
    Ok(())
}

/// Waits for Ctrl-C (SIGINT) *or* SIGTERM. Catching SIGTERM is essential so
/// a normal `kill <pid>` or systemd stop runs our Drop impls instead of the
/// default terminate-immediately handler.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        use tokio::signal::unix::{signal, SignalKind};
        let mut s = signal(SignalKind::terminate()).expect("install SIGTERM handler");
        s.recv().await;
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => info!("SIGINT received; shutting down"),
        _ = terminate => info!("SIGTERM received; shutting down"),
    }
}

/// Builds the full application router. Extracted from [`run`] so tests can
/// mount every route against a pre-configured orchestrator without binding a
/// socket or starting the reconcile loop.
pub fn build_router(app_state: AppState) -> axum::Router {
    let max_body_bytes = app_state.max_body_bytes;
    axum::Router::new()
        // Single-page UI
        .route("/", get(index_page))
        // Live dashboard regions, morphed in on each poll (htmx + idiomorph)
        .route("/fragment/dashboard", get(dashboard_fragment))
        // Embedded front-end assets (htmx, idiomorph)
        .route("/assets/{file}", get(crate::ui::assets::serve_asset))
        // REST API
        .route("/api/status", get(get_app_state))
        .route("/api/token-count", post(proxy::count_tokens))
        .route("/api/gpu", get(crate::api::media::status))
        .route("/api/gpu/run/{worker}", post(crate::api::media::run))
        .route("/api/gpu/recover", post(crate::api::media::recover))
        .route("/api/settings", get(get_settings).put(update_settings))
        .route("/api/models", get(list_models).post(create_model))
        .route("/api/models/scan", post(scan_models_folder))
        .route("/api/models/reconcile", post(reconcile_models_folder))
        .route("/api/models/validate", post(validate_model))
        .route("/api/models/{id}", put(update_model).delete(delete_model))
        .route("/api/models/{id}/chat-template", get(model_chat_template))
        .route("/api/models/{id}/load", post(load_model))
        .route("/api/models/{id}/stop", post(stop_model))
        .route(
            "/api/backends/{backend}/release-idle",
            post(release_idle_backend),
        )
        .route("/api/service/restart", post(restart_service))
        .route("/api/files", get(list_files))
        .route("/api/gguf-info", get(gguf_info))
        .route("/api/gpus/tags", put(update_gpu_tags))
        .route("/api/presets", get(list_presets).post(create_preset))
        .route(
            "/api/presets/{id}",
            put(update_preset).delete(delete_preset),
        )
        .route("/api/aliases", get(list_aliases).post(create_alias))
        .route(
            "/api/aliases/{alias}",
            put(update_alias).delete(delete_alias),
        )
        // OpenAI-compatible surface
        .route("/v1/models", get(proxy::list_v1_models))
        .route("/v1/{*rest}", any(proxy::proxy_handler))
        .route("/tokenize", post(proxy::proxy_handler))
        .route("/detokenize", post(proxy::proxy_handler))
        // Liveness
        .route("/healthz", get(proxy::healthz))
        .layer(axum::extract::DefaultBodyLimit::max(max_body_bytes))
        .with_state(app_state)
}

/// Sort/filter the browser replays on every poll. Absent fields fall back to
/// the first-paint defaults (name ascending, no filter).
#[derive(serde::Deserialize, Default)]
struct DashboardQuery {
    sort: Option<String>,
    dir: Option<String>,
    q: Option<String>,
}

/// The four live dashboard regions (host, GPUs, events, models), pre-formatted
/// and ready to drop into either the full page or the poll fragment. Built once
/// per request so first paint and every poll render from identical data.
struct LiveData {
    system: SystemDisplay,
    gpus: Vec<GpuDisplay>,
    gpu_totals: GpuTotals,
    events: Vec<EventDisplay>,
    models: Vec<ModelDisplay>,
    has_any_models: bool,
    sort_key: String,
    sort_dir_class: String,
    sort_aria: String,
}

/// Snapshots host/GPU/event/model state and applies the requested sort+filter.
/// Activity counters come from the live process runtimes, overlaid onto the
/// per-model display built from static config.
async fn collect_live_data(state: &AppState, sort: &str, dir: &str, query: &str) -> LiveData {
    let gpus = state.list_gpus().await;
    let models = state.list_models().await;
    let runtimes = state.model_runtimes().await;
    let events = state.recent_events().await;
    let sys = state.system_stats();
    let (gpu_cap, display_cap) = {
        let s = state.settings().await;
        (s.gpu_vram_cap_pct, s.display_gpu_vram_cap_pct)
    };

    let has_any_models = !models.is_empty();
    let perf = state.perf_snapshot();
    let displays = tokio::task::spawn_blocking(move || {
        models
            .iter()
            .map(|m| {
                let rt = runtimes.get(&m.id).copied().unwrap_or_default();
                ModelDisplay::from_model(m)
                    .with_runtime(rt.instances, rt.active, rt.pending)
                    .with_perf(perf.get(&m.id))
            })
            .collect::<Vec<_>>()
    })
    .await
    .unwrap_or_else(|e| {
        error!(error = %e, "failed to build dashboard model display rows");
        Vec::new()
    });

    let model_sort = ModelSort::new(sort, dir);
    let models = sort_and_filter(displays, model_sort, query);

    LiveData {
        system: SystemDisplay::from_stats(sys),
        gpu_totals: GpuTotals::from_gpus(&gpus),
        gpus: gpus
            .iter()
            .map(|g| GpuDisplay::from_gpu(g, gpu_cap, display_cap))
            .collect(),
        events: events
            .into_iter()
            .map(|e| EventDisplay::new(e.ts, e.level, e.message))
            .collect(),
        models,
        has_any_models,
        sort_key: model_sort.key.to_string(),
        sort_dir_class: model_sort.dir_class().to_string(),
        sort_aria: model_sort.aria().to_string(),
    }
}

async fn index_page(State(state): State<AppState>) -> impl IntoResponse {
    // First paint uses the default ordering; the browser then polls
    // /fragment/dashboard with its own sort/filter choices.
    let live = collect_live_data(&state, "file-size", "desc", "").await;
    let tpl = DashboardTemplate {
        title: "Dashboard".into(),
        system: live.system,
        gpus: live.gpus,
        gpu_totals: live.gpu_totals,
        events: live.events,
        models: live.models,
        has_any_models: live.has_any_models,
        sort_key: live.sort_key,
        sort_dir_class: live.sort_dir_class,
        sort_aria: live.sort_aria,
        server_port: state.server_port,
    };
    Html(tpl.render().unwrap())
}

/// Poll endpoint: renders only the live regions, each wrapped for an idiomorph
/// out-of-band swap. The browser calls this on its polling interval with the
/// active sort column/direction and filter text.
async fn dashboard_fragment(
    State(state): State<AppState>,
    Query(query): Query<DashboardQuery>,
) -> impl IntoResponse {
    let sort = query.sort.as_deref().unwrap_or("file-size");
    let dir = query.dir.as_deref().unwrap_or("desc");
    let q = query.q.as_deref().unwrap_or("");
    let live = collect_live_data(&state, sort, dir, q).await;
    let tpl = DashboardFragmentTemplate {
        system: live.system,
        gpus: live.gpus,
        gpu_totals: live.gpu_totals,
        events: live.events,
        models: live.models,
        has_any_models: live.has_any_models,
        sort_key: live.sort_key,
        sort_dir_class: live.sort_dir_class,
        sort_aria: live.sort_aria,
    };
    Html(tpl.render().unwrap())
}
