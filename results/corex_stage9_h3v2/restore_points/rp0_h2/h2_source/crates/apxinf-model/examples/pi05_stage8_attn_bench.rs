//! Stage 8 H2 A/B bench: static vs cuBLAS MQA attention on the exact PI0.5
//! CoreX shapes (prefix 712×8×256 over 712 keys; denoise 50×8×256 over 762
//! keys). No checkpoint needed — timing and cross-path correctness only.
//!
//! Build:
//! ```text
//! RUSTFLAGS='-L /usr/local/corex-4.4.0/lib64' cargo build --release \
//!     --features cuda,corex -p apxinf-model --example pi05_stage8_attn_bench
//! ```

use std::time::Instant;

use apxinf_core::{Backend, DType, Tensor};
use apxinf_cuda::{kernels::attention::{mha_bf16, mqa_bf16}, CudaBackend};

fn lcg_bf16(len: usize, scale: f32) -> Vec<half::bf16> {
    let mut state = 0x1234_5678u32;
    (0..len)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223).wrapping_add(i as u32);
            let v = ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0 * scale;
            half::bf16::from_f32(v)
        })
        .collect()
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = CudaBackend::new(0)?;
    let ctx = backend.context();
    let cases: [(&str, usize, usize, usize, usize); 2] = [
        ("prefix", 712, 712, 8, 256),
        ("denoise", 50, 762, 8, 256),
    ];
    let mut report = serde_json::json!({});
    for (label, qt, kt, heads, hd) in cases {
        let q = backend.to_device(&Tensor::from_bf16(
            vec![qt, heads, hd],
            &lcg_bf16(qt * heads * hd, 0.05),
        )?)?;
        let k = backend.to_device(&Tensor::from_bf16(
            vec![kt, hd],
            &lcg_bf16(kt * hd, 0.05),
        )?)?;
        let v = backend.to_device(&Tensor::from_bf16(
            vec![kt, hd],
            &lcg_bf16(kt * hd, 0.05),
        )?)?;

        // ---- static path (env forces the original kernel) ----
        std::env::set_var("APXINF_COREX_STATIC_ATTN", "1");
        let out_static = mqa_bf16(ctx, &q, &k, &v, kt)?;
        let mut static_ms = Vec::new();
        for _ in 0..3 {
            let o = mqa_bf16(ctx, &q, &k, &v, kt)?;
            backend.synchronize()?;
            drop(o);
        }
        for _ in 0..35 {
            backend.synchronize()?;
            let t = Instant::now();
            let o = mqa_bf16(ctx, &q, &k, &v, kt)?;
            backend.synchronize()?;
            static_ms.push(elapsed_ms(t));
            drop(o);
        }

        // ---- cublas path (env cleared) ----
        std::env::remove_var("APXINF_COREX_STATIC_ATTN");
        let out_cublas = mqa_bf16(ctx, &q, &k, &v, kt)?;
        let mut cublas_ms = Vec::new();
        for _ in 0..3 {
            let o = mqa_bf16(ctx, &q, &k, &v, kt)?;
            backend.synchronize()?;
            drop(o);
        }
        for _ in 0..35 {
            backend.synchronize()?;
            let t = Instant::now();
            let o = mqa_bf16(ctx, &q, &k, &v, kt)?;
            backend.synchronize()?;
            cublas_ms.push(elapsed_ms(t));
            drop(o);
        }

        // ---- cross-path correctness ----
        let a = backend.to_cpu(&out_static)?.to_f32_vec()?;
        let b = backend.to_cpu(&out_cublas)?.to_f32_vec()?;
        let mut dot = 0.0f64;
        let (mut na, mut nb, mut max_abs) = (0.0f64, 0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b.iter()) {
            let (x, y) = (f64::from(*x), f64::from(*y));
            dot += x * y;
            na += x * x;
            nb += y * y;
            max_abs = max_abs.max((x - y).abs());
        }
        let cosine = dot / (na * nb).sqrt();
        let static_med = median(static_ms);
        let cublas_med = median(cublas_ms);
        report[label] = serde_json::json!({
            "shape": {"query_tokens": qt, "key_tokens": kt, "heads": heads, "head_dim": hd},
            "static_ms": static_med,
            "cublas_ms": cublas_med,
            "speedup": static_med / cublas_med,
            "cross_path": {"max_abs": max_abs, "cosine": cosine},
        });
        eprintln!(
            "{label}: static {static_med:.3} ms  cublas {cublas_med:.3} ms  speedup {:.1}x  max_abs {max_abs:.3e} cosine {cosine:.6}",
            static_med / cublas_med
        );
    }

    // ---- vision MHA: 2 views × 256 tokens, 16 heads, head_dim 72 ----
    {
        let (label, tpb, heads, hd, total) = ("vision_mha", 256usize, 16usize, 72usize, 512usize);
        let mk = |seed_shift: u32| -> Vec<half::bf16> {
            let mut state = 0x1234_5678u32 ^ seed_shift;
            (0..total * heads * hd)
                .map(|i| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223).wrapping_add(i as u32);
                    let v = ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0 * 0.05;
                    half::bf16::from_f32(v)
                })
                .collect()
        };
        let q = backend.to_device(&Tensor::from_bf16(vec![total, heads, hd], &mk(1))?)?;
        let k = backend.to_device(&Tensor::from_bf16(vec![total, heads, hd], &mk(2))?)?;
        let v = backend.to_device(&Tensor::from_bf16(vec![total, heads, hd], &mk(3))?)?;

        std::env::set_var("APXINF_COREX_STATIC_ATTN", "1");
        let out_static = mha_bf16(ctx, &q, &k, &v, tpb)?;
        let mut static_ms = Vec::new();
        for _ in 0..3 {
            let o = mha_bf16(ctx, &q, &k, &v, tpb)?;
            backend.synchronize()?;
            drop(o);
        }
        for _ in 0..35 {
            backend.synchronize()?;
            let t = Instant::now();
            let o = mha_bf16(ctx, &q, &k, &v, tpb)?;
            backend.synchronize()?;
            static_ms.push(elapsed_ms(t));
            drop(o);
        }

        std::env::remove_var("APXINF_COREX_STATIC_ATTN");
        let out_cublas = mha_bf16(ctx, &q, &k, &v, tpb)?;
        let mut cublas_ms = Vec::new();
        for _ in 0..3 {
            let o = mha_bf16(ctx, &q, &k, &v, tpb)?;
            backend.synchronize()?;
            drop(o);
        }
        for _ in 0..35 {
            backend.synchronize()?;
            let t = Instant::now();
            let o = mha_bf16(ctx, &q, &k, &v, tpb)?;
            backend.synchronize()?;
            cublas_ms.push(elapsed_ms(t));
            drop(o);
        }

        let a = backend.to_cpu(&out_static)?.to_f32_vec()?;
        let b = backend.to_cpu(&out_cublas)?.to_f32_vec()?;
        let mut dot = 0.0f64;
        let (mut na, mut nb, mut max_abs) = (0.0f64, 0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b.iter()) {
            let (x, y) = (f64::from(*x), f64::from(*y));
            dot += x * y;
            na += x * x;
            nb += y * y;
            max_abs = max_abs.max((x - y).abs());
        }
        let cosine = dot / (na * nb).sqrt();
        let static_med = median(static_ms);
        let cublas_med = median(cublas_ms);
        report[label] = serde_json::json!({
            "shape": {"tokens_per_batch": tpb, "batches": total / tpb, "heads": heads, "head_dim": hd},
            "static_ms": static_med,
            "cublas_ms": cublas_med,
            "speedup": static_med / cublas_med,
            "cross_path": {"max_abs": max_abs, "cosine": cosine},
        });
        eprintln!(
            "{label}: static {static_med:.3} ms  cublas {cublas_med:.3} ms  speedup {:.1}x  max_abs {max_abs:.3e} cosine {cosine:.6}",
            static_med / cublas_med
        );
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    eprintln!("STAGE8-ATTN-BENCH-DONE");
    Ok(())
}
