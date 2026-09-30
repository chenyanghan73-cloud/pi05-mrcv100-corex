//! Stage 8 profiling harness for PI0.5 BF16 (observational only).
//!
//! Decomposes one BF16 inference into its physical stages (vision tower,
//! prefix embedding, prefix forward, modulation prep, denoise loop) using
//! device synchronization between stages, measures eager vs CUDA-graph
//! replay latency, verifies eager↔graph parity, and dumps the model config
//! and device caps. It changes no inference path: every number comes from the
//! existing `pub` PI0.5 model API.
//!
//! Build:
//! ```text
//! RUSTFLAGS='-L /usr/local/corex-4.4.0/lib64' cargo build --release \
//!     --features cuda,corex -p apxinf-model --example pi05_stage8_profile
//! ```
//! Run:
//! ```text
//! LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 \
//!     target/release/examples/pi05_stage8_profile [checkpoint-dir] [stage-runs] [bench-runs]
//! ```
//! JSON is printed to stdout; progress goes to stderr.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use apxinf_core::{Backend, DType, Tensor};
use apxinf_cuda::{CudaBackend, CudaBuffer};
use apxinf_model::pi05::{
    build_bf16_model, capture_patches, upload_time_embeddings_bf16, Bf16Model, Bf16Weights,
    Pi05Config, Pi05Weights,
};

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn stats(mut samples: Vec<f64>) -> serde_json::Value {
    samples.sort_by(|a, b| a.partial_cmp(b).expect("finite timing sample"));
    let n = samples.len();
    let pick = |q: f64| samples[((n as f64 - 1.0) * q) as usize];
    let mean = samples.iter().sum::<f64>() / n as f64;
    serde_json::json!({
        "n": n,
        "p05": pick(0.05),
        "p50": pick(0.50),
        "p95": pick(0.95),
        "mean": mean,
        "min": samples[0],
        "max": samples[n - 1],
    })
}

fn compare_f32(expected: &[f32], observed: &[f32]) -> serde_json::Value {
    let mut dot = 0.0f64;
    let mut norm_e = 0.0f64;
    let mut norm_o = 0.0f64;
    let mut max_abs = 0.0f64;
    for (a, b) in expected.iter().zip(observed.iter()) {
        let (a, b) = (f64::from(*a), f64::from(*b));
        dot += a * b;
        norm_e += a * a;
        norm_o += b * b;
        max_abs = max_abs.max((a - b).abs());
    }
    serde_json::json!({
        "max_abs": max_abs,
        "cosine": if norm_e > 0.0 && norm_o > 0.0 { dot / (norm_e * norm_o).sqrt() } else { 1.0 },
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "/home/as/AsTestLog/han_afp/pi05_model".to_string());
    let stage_runs: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(7);
    let bench_runs: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(30);

    let caps = apxinf_cuda::CudaDeviceCaps::query(0)?;
    eprintln!(
        "device: {} sm{} ({} SMs), compute {}.{}, family {:?}",
        caps.device_name,
        caps.sm,
        caps.multiprocessor_count,
        caps.compute_major,
        caps.compute_minor,
        caps.arch_family
    );

    let mut config =
        Pi05Config::from_json_file(Path::new(&checkpoint).join("config.json").as_path())?;
    config.num_views = 2; // benchmark workload: image + image2
    let config = Arc::new(config);
    let patch_rows = config.num_views * config.patches_per_view();
    let patch_width = 3 * config.patch_size * config.patch_size;
    let token_count = config.max_token_len;
    let prefix_tokens = patch_rows + token_count;
    eprintln!(
        "config: views={} image={} patch={} patches={}x{} prefix_tokens={} H={} D={} steps={}",
        config.num_views,
        config.image_size,
        config.patch_size,
        patch_rows,
        patch_width,
        prefix_tokens,
        config.action_horizon,
        config.action_dim,
        config.num_flow_steps
    );

    let backend = Arc::new(CudaBackend::new(0)?);
    eprintln!("loading π0.5 checkpoint from {checkpoint} ...");
    let load_start = Instant::now();
    let host_weights = Pi05Weights::from_safetensors(&config, Path::new(&checkpoint))?;
    let weights = Arc::new(Bf16Weights::from_host(
        &host_weights,
        &*backend,
        config.language_dual_geglu_shape_possible(),
    )?);
    drop(host_weights);
    let model: Bf16Model = build_bf16_model(backend.clone(), config.clone(), weights)?;
    let embeddings = upload_time_embeddings_bf16(&config, &*backend)?;
    eprintln!("model loaded in {:.1}s", elapsed_ms(load_start) / 1000.0);

    // Deterministic inputs. Values do not affect BF16 GEMM timing; zeros keep
    // every profiling run bit-reproducible. Shapes match the benchmark exactly.
    // `CapturedGraph::update_inputs` copies host→device, so the host tensors
    // must stay alive alongside their device mirrors.
    let host_patches = Tensor::zeros(vec![patch_rows, patch_width], DType::BF16);
    let host_noise = Tensor::zeros(
        vec![config.action_horizon, config.action_dim],
        DType::BF16,
    );
    let patches = backend.to_device(&host_patches)?;
    let noise = backend.to_device(&host_noise)?;
    let token_bytes: Vec<u8> = std::iter::repeat(0u32)
        .take(token_count)
        .flat_map(u32::to_ne_bytes)
        .collect();
    let tokens = CudaBuffer::alloc_zeros(token_bytes.len(), backend.device_id())?;
    tokens
        .copy_from_host(&token_bytes)
        .map_err(|e| e.to_string())?;

    // ---------------- warmup ----------------
    for _ in 0..3 {
        let out = model.infer(&patches, &tokens, token_count, &noise, &embeddings)?;
        backend.synchronize()?;
        drop(out);
    }

    // ---------------- eager latency ----------------
    let mut eager_ms = Vec::with_capacity(bench_runs);
    for _ in 0..bench_runs {
        backend.synchronize()?;
        let t = Instant::now();
        let out = model.infer(&patches, &tokens, token_count, &noise, &embeddings)?;
        backend.synchronize()?;
        eager_ms.push(elapsed_ms(t));
        drop(out);
    }
    eprintln!(
        "eager full-infer: p50 {:.2} ms (n={bench_runs})",
        stats(eager_ms.clone())["p50"]
    );

    // ---------------- graph capture + replay latency ----------------
    let mut graph_state = serde_json::Value::String("unattempted".into());
    let mut replay_ms: Vec<f64> = Vec::new();
    let mut update_replay_ms: Vec<f64> = Vec::new();
    let mut eager_vs_graph = serde_json::Value::Null;
    match capture_patches(
        &model,
        &patches,
        &tokens,
        token_count,
        &noise,
        &embeddings,
    ) {
        Ok(graph) => {
            graph_state = serde_json::Value::String("captured".into());
            eprintln!("cuda graph capture: OK");
            graph.replay_and_synchronize()?;
            for _ in 0..bench_runs {
                backend.synchronize()?;
                let t = Instant::now();
                graph.replay_and_synchronize()?;
                replay_ms.push(elapsed_ms(t));
            }
            eprintln!(
                "graph replay: p50 {:.2} ms (n={bench_runs})",
                stats(replay_ms.clone())["p50"]
            );
            let token_ids = vec![0u32; token_count];
            for _ in 0..bench_runs {
                backend.synchronize()?;
                let t = Instant::now();
                graph.update_inputs(&host_patches, &token_ids, &host_noise)?;
                graph.replay_and_synchronize()?;
                update_replay_ms.push(elapsed_ms(t));
            }
            eprintln!(
                "graph update+replay: p50 {:.2} ms (n={bench_runs})",
                stats(update_replay_ms.clone())["p50"]
            );

            let eager_out = model.infer(&patches, &tokens, token_count, &noise, &embeddings)?;
            backend.synchronize()?;
            graph.update_inputs(&host_patches, &token_ids, &host_noise)?;
            graph.replay_and_synchronize()?;
            let host_eager = backend.to_cpu(&eager_out)?.to_f32_vec()?;
            let host_graph = backend.to_cpu(graph.output())?.to_f32_vec()?;
            eager_vs_graph = compare_f32(&host_eager, &host_graph);
            eprintln!("eager vs graph parity: {eager_vs_graph}");
        }
        Err(error) => {
            graph_state = serde_json::Value::String(format!("failed: {error}"));
            eprintln!("[stage8] graph capture FAILED: {error}");
        }
    }

    // ---------------- stage decomposition ----------------
    let dt = -config.flow_start_time / config.num_flow_steps as f32;
    let mut vision_ms = Vec::with_capacity(stage_runs);
    let mut embed_ms = Vec::with_capacity(stage_runs);
    let mut prefix_ms = Vec::with_capacity(stage_runs);
    let mut modulation_ms = Vec::with_capacity(stage_runs);
    let mut denoise_ms = Vec::with_capacity(stage_runs);
    let mut stage_sum_ms = Vec::with_capacity(stage_runs);
    let mut steps_ms = vec![Vec::with_capacity(stage_runs); config.num_flow_steps];
    let mut steps_sum_ms = Vec::with_capacity(stage_runs);
    let mut inline_vs_precomputed = serde_json::Value::Null;

    for run in 0..stage_runs {
        backend.synchronize()?;
        let t_run = Instant::now();

        let t = Instant::now();
        let vision = model.encode_vision(&patches)?;
        backend.synchronize()?;
        vision_ms.push(elapsed_ms(t));

        let t = Instant::now();
        let prefix_input = model.embed_prefix(&vision, &tokens, token_count)?;
        backend.synchronize()?;
        embed_ms.push(elapsed_ms(t));

        let t = Instant::now();
        let prefix = model.prefix_forward(&prefix_input)?;
        backend.synchronize()?;
        prefix_ms.push(elapsed_ms(t));

        let t = Instant::now();
        let modulation = model.prepare_all_modulation(&embeddings)?;
        backend.synchronize()?;
        modulation_ms.push(elapsed_ms(t));

        let t = Instant::now();
        let action = model.denoise_all_steps_with_modulation(&noise, &modulation, &prefix)?;
        backend.synchronize()?;
        denoise_ms.push(elapsed_ms(t));

        // Per-step timing through the inline path (denoise_step re-prepares the
        // step modulation; the captured graph uses precomputed modulation).
        let mut state = noise.clone();
        let mut steps_sum = 0.0f64;
        for (step, embedding) in embeddings.iter().enumerate() {
            let t = Instant::now();
            state = model.denoise_step(&state, embedding, &prefix, dt)?;
            backend.synchronize()?;
            let ms = elapsed_ms(t);
            steps_ms[step].push(ms);
            steps_sum += ms;
        }
        steps_sum_ms.push(steps_sum);

        stage_sum_ms.push(elapsed_ms(t_run));
        if run == 0 {
            let host_inline = backend.to_cpu(&state)?.to_f32_vec()?;
            let host_pre = backend.to_cpu(&action)?.to_f32_vec()?;
            inline_vs_precomputed = compare_f32(&host_pre, &host_inline);
        }
        drop((vision, prefix_input, prefix, modulation, action, state));
    }

    let report = serde_json::json!({
        "stage": "stage8_phase2_profile",
        "checkpoint": checkpoint,
        "device": {
            "name": caps.device_name,
            "sm": caps.sm,
            "sms": caps.multiprocessor_count,
            "compute": format!("{}.{}", caps.compute_major, caps.compute_minor),
        },
        "config": {
            "views": config.num_views,
            "image_size": config.image_size,
            "patch_size": config.patch_size,
            "patch_rows": patch_rows,
            "patch_width": patch_width,
            "action_horizon": config.action_horizon,
            "action_dim": config.action_dim,
            "num_flow_steps": config.num_flow_steps,
            "max_token_len": config.max_token_len,
            "prefix_tokens": prefix_tokens,
            "vision": {
                "width": config.vision_width,
                "depth": config.vision_depth,
                "mlp_dim": config.vision_mlp_dim,
                "heads": config.vision_heads,
                "head_dim": config.vision_head_dim,
            },
            "language": {
                "width": config.language.width,
                "depth": config.language.depth,
                "mlp_dim": config.language.mlp_dim,
                "heads": config.language.num_heads,
                "kv_heads": config.language.num_kv_heads,
                "head_dim": config.language.head_dim,
            },
            "action_expert": {
                "width": config.action_expert.width,
                "depth": config.action_expert.depth,
                "mlp_dim": config.action_expert.mlp_dim,
                "heads": config.action_expert.num_heads,
                "kv_heads": config.action_expert.num_kv_heads,
                "head_dim": config.action_expert.head_dim,
            },
        },
        "eager_infer_ms": stats(eager_ms),
        "graph_state": graph_state,
        "graph_replay_ms": stats(replay_ms),
        "graph_update_replay_ms": stats(update_replay_ms),
        "eager_vs_graph": eager_vs_graph,
        "stages": {
            "vision": stats(vision_ms),
            "embed_prefix": stats(embed_ms),
            "prefix": stats(prefix_ms),
            "modulation": stats(modulation_ms),
            "denoise_precomputed": stats(denoise_ms),
            "denoise_steps_inline_sum": stats(steps_sum_ms),
            "stage_sum": stats(stage_sum_ms),
        },
        "denoise_steps_ms": steps_ms
            .iter()
            .map(|samples| stats(samples.clone()))
            .collect::<Vec<_>>(),
        "inline_vs_precomputed_final_state": inline_vs_precomputed,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    eprintln!("STAGE8-PROFILE-DONE");
    Ok(())
}
