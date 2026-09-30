// Stage9 PHASE C (runbook §13) — CoreX / cuBLAS dtype-combination microprobe.
//
// Question: can cublasGemmStridedBatchedEx on CoreX (CUDA 10.2 variant,
// cublas 10.2.3.254, MRC-V100 sm71) execute the combos H3-v2 needs, at the
// exact vision-MHA shapes (tpb=256, heads=16, hd=72, batches=2, ld=1152)?
//
//   combo A : BF16 x BF16 -> BF16   (old H3-v1 scores/AV; known-good ref)
//   combo B : BF16 x BF16 -> FP32   (V2-A scores: FP32 logits workspace) KEY
//   combo C : FP32 x FP32 -> FP32   (V2-B AV fallback option)
//   combo D : BF16 x FP32 -> BF16   (mixed inputs; expected UNSUPPORTED)
//   combo E : FP32 x FP32 -> BF16   (V2-B AV alternative)
//
// Plus: the planned V2-A softmax kernel (FP32 in -> BF16 out, separate probs
// buffer, warp-per-row — mirror of softmax_scalar_bf16_kernel) validated
// against a CPU reference, and full-pipeline A/B (v1 adapter vs v2a) with
// accuracy vs a CPU FP64 static-emulation and timing.
//
// Build:
//   /usr/local/corex-4.4.0/bin/clang++ -x ivcore \
//     -I/usr/local/corex-4.4.0/include -O3 -std=c++17 -DCOREX_BUILD \
//     cublas_fp32_logits_probe.cu -o cublas_fp32_logits_probe \
//     -L/usr/local/corex-4.4.0/lib64 -lcublas -lcudart -lstdc++
// Run: LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 ./cublas_fp32_logits_probe

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// CoreX CUDA 10.2: the computeType parameter of Gemm(Ex) is cudaDataType.
#define GEMM_COMPUTE_TYPE CUDA_R_32F

#define CUDA_CHECK(expr)                                                    \
  do {                                                                      \
    cudaError_t status_ = (expr);                                           \
    if (status_ != cudaSuccess) {                                           \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(status_), \
              __FILE__, __LINE__);                                          \
      return 1;                                                             \
    }                                                                       \
  } while (0)

static const int kTpb = 256;    // tokens per batch (view)
static const int kHeads = 16;
static const int kHd = 72;
static const int kViews = 2;
static const int kTotal = kTpb * kViews;  // 512
static const int kLd = kHeads * kHd;      // 1152

// ── device helpers (mirrors kernels/custom/reduction.cuh) ────────────────
__device__ __forceinline__ float warp_sum_all_p(float value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  return value;
}
__device__ __forceinline__ float warp_max_p(float value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  return value;
}

// ── kernels ───────────────────────────────────────────────────────────────
// v1: in-place BF16 row softmax (verbatim structure of
// softmax_scalar_bf16_kernel in kernels/custom/attention.cuh L869)
__global__ void softmax_scalar_bf16_kernel_p(
    __nv_bfloat16* data, int rows, int cols) {
  constexpr int kIters = 32;  // kSoftmaxMaxCols / 32
  int lane = threadIdx.x;
  int row = blockIdx.x;
  if (row >= rows) return;
  __nv_bfloat16* source = data + static_cast<int64_t>(row) * cols;
  float values[kIters];
  float maximum = -1.0e30f;
#pragma unroll
  for (int iteration = 0; iteration < kIters; ++iteration) {
    int col = iteration * 32 + lane;
    float value = col < cols ? __bfloat162float(source[col]) : -1.0e30f;
    values[iteration] = value;
    maximum = fmaxf(maximum, value);
  }
  maximum = warp_max_p(maximum);
  float sum = 0.0f;
#pragma unroll
  for (int iteration = 0; iteration < kIters; ++iteration) {
    values[iteration] = __expf(values[iteration] - maximum);
    sum += values[iteration];
  }
  sum = warp_sum_all_p(sum);
  float inverse = 1.0f / sum;
#pragma unroll
  for (int iteration = 0; iteration < kIters; ++iteration) {
    int col = iteration * 32 + lane;
    if (col < cols) {
      source[col] = __float2bfloat16(values[iteration] * inverse);
    }
  }
}

// V2-A candidate: FP32 logits in -> BF16 probs out (separate buffer),
// FP32 internal, warp-per-row — same structure as above.
__global__ void softmax_scalar_f32_bf16_kernel_p(
    const float* __restrict__ in, __nv_bfloat16* __restrict__ out,
    int rows, int cols) {
  constexpr int kIters = 32;
  int lane = threadIdx.x;
  int row = blockIdx.x;
  if (row >= rows) return;
  const float* source = in + static_cast<int64_t>(row) * cols;
  __nv_bfloat16* dest = out + static_cast<int64_t>(row) * cols;
  float values[kIters];
  float maximum = -1.0e30f;
#pragma unroll
  for (int iteration = 0; iteration < kIters; ++iteration) {
    int col = iteration * 32 + lane;
    float value = col < cols ? source[col] : -1.0e30f;
    values[iteration] = value;
    maximum = fmaxf(maximum, value);
  }
  maximum = warp_max_p(maximum);
  float sum = 0.0f;
#pragma unroll
  for (int iteration = 0; iteration < kIters; ++iteration) {
    values[iteration] = __expf(values[iteration] - maximum);
    sum += values[iteration];
  }
  sum = warp_sum_all_p(sum);
  float inverse = 1.0f / sum;
#pragma unroll
  for (int iteration = 0; iteration < kIters; ++iteration) {
    int col = iteration * 32 + lane;
    if (col < cols) {
      dest[col] = __float2bfloat16(values[iteration] * inverse);
    }
  }
}

// ── host helpers ──────────────────────────────────────────────────────────
static uint32_t lcg(uint32_t& state, uint32_t i) {
  state = state * 1664525u + 1013904223u + i;
  return state;
}

static std::vector<__nv_bfloat16> make_bf16(size_t len, uint32_t seed,
                                            float scale) {
  std::vector<__nv_bfloat16> v(len);
  uint32_t state = 0x1234u ^ seed;
  for (size_t i = 0; i < len; ++i) {
    float x = ((lcg(state, (uint32_t)i) >> 8) / 16777216.0f - 0.5f) * 2.0f *
              scale;
    v[i] = __float2bfloat16(x);
  }
  return v;
}

struct ComboResult {
  const char* name;
  const char* a_type;
  const char* b_type;
  const char* c_type;
  int status;          // 0 == success
  const char* verdict; // SUPPORTED / UNSUPPORTED / ERROR
  double max_abs;      // vs CPU FP64 logits reference
  double mean_abs;
  double ms;           // average per call (scores config, both views)
};

// Run ONE scores GEMM (per-view loop, head-batched) with configurable dtypes.
static int run_scores_combo(cublasHandle_t handle, cudaStream_t stream,
                            const void* d_k, const void* d_q, void* d_c,
                            cudaDataType a_type, cudaDataType b_type,
                            cudaDataType c_type) {
  const float scale = rsqrtf((float)kHd);
  const float zero = 0.0f;
  for (int view = 0; view < kViews; ++view) {
    const char* k_view =
        static_cast<const char*>(d_k) +
        (int64_t)view * kTpb * kLd * (a_type == CUDA_R_32F ? 4 : 2);
    const char* q_view =
        static_cast<const char*>(d_q) +
        (int64_t)view * kTpb * kLd * (b_type == CUDA_R_32F ? 4 : 2);
    char* c_view = static_cast<char*>(d_c) +
                   (int64_t)view * kHeads * kTpb * kTpb *
                       (c_type == CUDA_R_32F ? 4 : 2);
    cublasStatus_t status = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, kTpb, kTpb, kHd, &scale,
        k_view, a_type, kLd, kHd,
        q_view, b_type, kLd, kHd,
        &zero, c_view, c_type, kTpb,
        (long long)kTpb * kTpb, kHeads,
        GEMM_COMPUTE_TYPE, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) return (int)status;
  }
  return 0;
}

// ── full adapters (verbatim structure of h3.patch v1 / planned V2-A) ──────
// v1: scores -> BF16 logits workspace, in-place BF16 softmax, AV BF16.
static int pipeline_v1(cublasHandle_t handle, cudaStream_t stream,
                       const __nv_bfloat16* d_q, const __nv_bfloat16* d_k,
                       const __nv_bfloat16* d_v, __nv_bfloat16* d_out,
                       __nv_bfloat16* logits_ws) {
  const float scale = rsqrtf((float)kHd);
  const float zero = 0.0f, one = 1.0f;
  for (int view = 0; view < kViews; ++view) {
    const __nv_bfloat16* k_view = d_k + (int64_t)view * kTpb * kLd;
    const __nv_bfloat16* q_view = d_q + (int64_t)view * kTpb * kLd;
    __nv_bfloat16* c_view = logits_ws + (int64_t)view * kHeads * kTpb * kTpb;
    cublasStatus_t s = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, kTpb, kTpb, kHd, &scale,
        k_view, CUDA_R_16BF, kLd, kHd,
        q_view, CUDA_R_16BF, kLd, kHd,
        &zero, c_view, CUDA_R_16BF, kTpb,
        (long long)kTpb * kTpb, kHeads,
        GEMM_COMPUTE_TYPE, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
  }
  softmax_scalar_bf16_kernel_p<<<kViews * kHeads * kTpb, 32, 0, stream>>>(
      logits_ws, kViews * kHeads * kTpb, kTpb);
  if (cudaGetLastError() != cudaSuccess) return -100;
  for (int view = 0; view < kViews; ++view) {
    const __nv_bfloat16* v_view = d_v + (int64_t)view * kTpb * kLd;
    const __nv_bfloat16* p_view =
        logits_ws + (int64_t)view * kHeads * kTpb * kTpb;
    __nv_bfloat16* o_view = d_out + (int64_t)view * kTpb * kLd;
    cublasStatus_t s = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, kHd, kTpb, kTpb, &one,
        v_view, CUDA_R_16BF, kLd, kHd,
        p_view, CUDA_R_16BF, kTpb, (long long)kTpb * kTpb,
        &zero, o_view, CUDA_R_16BF, kLd, kHd, kHeads,
        GEMM_COMPUTE_TYPE, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
  }
  return 0;
}

// V2-A candidate: scores -> FP32 logits workspace, FP32->BF16 softmax into a
// separate probs buffer, AV BF16 (identical to v1's AV).
static int pipeline_v2a(cublasHandle_t handle, cudaStream_t stream,
                        const __nv_bfloat16* d_q, const __nv_bfloat16* d_k,
                        const __nv_bfloat16* d_v, __nv_bfloat16* d_out,
                        float* logits_ws, __nv_bfloat16* probs_ws) {
  const float scale = rsqrtf((float)kHd);
  const float zero = 0.0f, one = 1.0f;
  for (int view = 0; view < kViews; ++view) {
    const __nv_bfloat16* k_view = d_k + (int64_t)view * kTpb * kLd;
    const __nv_bfloat16* q_view = d_q + (int64_t)view * kTpb * kLd;
    float* c_view = logits_ws + (int64_t)view * kHeads * kTpb * kTpb;
    cublasStatus_t s = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, kTpb, kTpb, kHd, &scale,
        k_view, CUDA_R_16BF, kLd, kHd,
        q_view, CUDA_R_16BF, kLd, kHd,
        &zero, c_view, CUDA_R_32F, kTpb,
        (long long)kTpb * kTpb, kHeads,
        GEMM_COMPUTE_TYPE, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
  }
  softmax_scalar_f32_bf16_kernel_p<<<kViews * kHeads * kTpb, 32, 0, stream>>>(
      logits_ws, probs_ws, kViews * kHeads * kTpb, kTpb);
  if (cudaGetLastError() != cudaSuccess) return -100;
  for (int view = 0; view < kViews; ++view) {
    const __nv_bfloat16* v_view = d_v + (int64_t)view * kTpb * kLd;
    const __nv_bfloat16* p_view =
        probs_ws + (int64_t)view * kHeads * kTpb * kTpb;
    __nv_bfloat16* o_view = d_out + (int64_t)view * kTpb * kLd;
    cublasStatus_t s = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, kHd, kTpb, kTpb, &one,
        v_view, CUDA_R_16BF, kLd, kHd,
        p_view, CUDA_R_16BF, kTpb, (long long)kTpb * kTpb,
        &zero, o_view, CUDA_R_16BF, kLd, kHd, kHeads,
        GEMM_COMPUTE_TYPE, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
  }
  return 0;
}

// ── main ──────────────────────────────────────────────────────────────────
int main() {
  const size_t qkv_elems = (size_t)kTotal * kHeads * kHd;        // 512*16*72
  const size_t logits_elems = (size_t)kViews * kHeads * kTpb * kTpb;

  std::vector<__nv_bfloat16> h_q = make_bf16(qkv_elems, 1, 0.5f);
  std::vector<__nv_bfloat16> h_k = make_bf16(qkv_elems, 2, 0.5f);
  std::vector<__nv_bfloat16> h_v = make_bf16(qkv_elems, 3, 0.5f);

  // CPU FP64 reference: logits, static-emulation output (FP64 chain -> BF16)
  std::vector<double> ref_logits(logits_elems);
  const double scale = 1.0 / sqrt((double)kHd);
  for (int view = 0; view < kViews; ++view) {
    for (int h = 0; h < kHeads; ++h) {
      for (int i = 0; i < kTpb; ++i) {
        for (int j = 0; j < kTpb; ++j) {
          double dot = 0.0;
          for (int d = 0; d < kHd; ++d) {
            double qv = __bfloat162float(
                h_q[((size_t)view * kTpb + i) * kLd + (size_t)h * kHd + d]);
            double kv = __bfloat162float(
                h_k[((size_t)view * kTpb + j) * kLd + (size_t)h * kHd + d]);
            dot += qv * kv;
          }
          ref_logits[(((size_t)view * kHeads + h) * kTpb + i) * kTpb + j] =
              scale * dot;
        }
      }
    }
  }
  std::vector<__nv_bfloat16> ref_out(qkv_elems);
  {
    std::vector<double> probs(kTpb);
    for (int view = 0; view < kViews; ++view) {
      for (int h = 0; h < kHeads; ++h) {
        for (int i = 0; i < kTpb; ++i) {
          const double* row =
              &ref_logits[(((size_t)view * kHeads + h) * kTpb + i) * kTpb];
          double m = row[0];
          for (int j = 1; j < kTpb; ++j) m = fmax(m, row[j]);
          double s = 0.0;
          for (int j = 0; j < kTpb; ++j) {
            probs[j] = exp(row[j] - m);
            s += probs[j];
          }
          for (int j = 0; j < kTpb; ++j) probs[j] /= s;
          for (int d = 0; d < kHd; ++d) {
            double acc = 0.0;
            for (int j = 0; j < kTpb; ++j) {
              double vv = __bfloat162float(
                  h_v[((size_t)view * kTpb + j) * kLd + (size_t)h * kHd + d]);
              acc += probs[j] * vv;
            }
            ref_out[((size_t)view * kTpb + i) * kLd + (size_t)h * kHd + d] =
                __float2bfloat16((float)acc);
          }
        }
      }
    }
  }

  // device buffers
  __nv_bfloat16 *d_q, *d_k, *d_v, *d_out, *d_logits_bf16, *d_probs_bf16;
  float *d_logits_f32, *d_q_f32, *d_k_f32;
  CUDA_CHECK(cudaMalloc(&d_q, qkv_elems * 2));
  CUDA_CHECK(cudaMalloc(&d_k, qkv_elems * 2));
  CUDA_CHECK(cudaMalloc(&d_v, qkv_elems * 2));
  CUDA_CHECK(cudaMalloc(&d_out, qkv_elems * 2));
  CUDA_CHECK(cudaMalloc(&d_logits_bf16, logits_elems * 2));
  CUDA_CHECK(cudaMalloc(&d_probs_bf16, logits_elems * 2));
  CUDA_CHECK(cudaMalloc(&d_logits_f32, logits_elems * 4));
  CUDA_CHECK(cudaMalloc(&d_q_f32, qkv_elems * 4));
  CUDA_CHECK(cudaMalloc(&d_k_f32, qkv_elems * 4));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), qkv_elems * 2,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), qkv_elems * 2,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), qkv_elems * 2,
                        cudaMemcpyHostToDevice));
  {
    std::vector<float> h_q32(qkv_elems), h_k32(qkv_elems);
    for (size_t i = 0; i < qkv_elems; ++i) {
      h_q32[i] = __bfloat162float(h_q[i]);
      h_k32[i] = __bfloat162float(h_k[i]);
    }
    CUDA_CHECK(cudaMemcpy(d_q_f32, h_q32.data(), qkv_elems * 4,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_f32, h_k32.data(), qkv_elems * 4,
                          cudaMemcpyHostToDevice));
  }

  cublasHandle_t handle;
  if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "cublasCreate failed\n");
    return 1;
  }
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cublasSetStream(handle, stream);

  printf("{\n");
  printf(" \"probe\": \"cublas_fp32_logits_probe\",\n");
  printf(" \"shapes\": {\"tpb\": %d, \"heads\": %d, \"hd\": %d, "
         "\"views\": %d, \"ld\": %d},\n", kTpb, kHeads, kHd, kViews, kLd);
  printf(" \"combos\": [\n");
  struct Combo {
    const char* name; const void* A; const void* B; void* C;
    cudaDataType at, bt, ct; const char* desc;
  } combos[] = {
    {"A_bf16xbf16_to_bf16", d_k, d_q, d_logits_bf16,
     CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, "old H3-v1 scores (reference)"},
    {"B_bf16xbf16_to_f32", d_k, d_q, d_logits_f32,
     CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, "V2-A scores: FP32 logits"},
    {"C_f32xf32_to_f32", d_k_f32, d_q_f32, d_logits_f32,
     CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, "V2-B AV fallback option"},
    {"D_bf16xf32_to_bf16", d_k, d_q_f32, d_logits_bf16,
     CUDA_R_16BF, CUDA_R_32F, CUDA_R_16BF, "mixed inputs (expect reject)"},
    {"E_f32xf32_to_bf16", d_k_f32, d_q_f32, d_logits_bf16,
     CUDA_R_32F, CUDA_R_32F, CUDA_R_16BF, "V2-B AV alternative"},
  };
  const int n_combos = 5;
  for (int ci = 0; ci < n_combos; ++ci) {
    Combo& c = combos[ci];
    int status = run_scores_combo(handle, stream, c.A, c.B, c.C,
                                  c.at, c.bt, c.ct);
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) status = -1;
    const char* verdict =
        status == 0 ? "SUPPORTED" : (status == -1 ? "RUNTIME_ERROR"
                                                  : "UNSUPPORTED");
    double max_abs = -1.0, mean_abs = -1.0, ms = -1.0;
    if (status == 0) {
      size_t n = logits_elems;
      std::vector<char> buf(n * (c.ct == CUDA_R_32F ? 4 : 2));
      CUDA_CHECK(cudaMemcpy(buf.data(), c.C, buf.size(),
                            cudaMemcpyDeviceToHost));
      max_abs = 0.0; mean_abs = 0.0;
      for (size_t i = 0; i < n; ++i) {
        double got = c.ct == CUDA_R_32F
            ? (double)reinterpret_cast<float*>(buf.data())[i]
            : (double)__bfloat162float(
                  reinterpret_cast<__nv_bfloat16*>(buf.data())[i]);
        double d = fabs(got - ref_logits[i]);
        if (d > max_abs) max_abs = d;
        mean_abs += d;
      }
      mean_abs /= (double)n;
      cudaEvent_t t0, t1;
      CUDA_CHECK(cudaEventCreate(&t0));
      CUDA_CHECK(cudaEventCreate(&t1));
      for (int i = 0; i < 5; ++i)
        run_scores_combo(handle, stream, c.A, c.B, c.C, c.at, c.bt, c.ct);
      CUDA_CHECK(cudaEventRecord(t0, stream));
      for (int i = 0; i < 30; ++i)
        run_scores_combo(handle, stream, c.A, c.B, c.C, c.at, c.bt, c.ct);
      CUDA_CHECK(cudaEventRecord(t1, stream));
      CUDA_CHECK(cudaEventSynchronize(t1));
      float msf = 0.0f;
      cudaEventElapsedTime(&msf, t0, t1);
      ms = msf / 30.0;
      cudaEventDestroy(t0);
      cudaEventDestroy(t1);
    }
    printf("  {\"name\": \"%s\", \"desc\": \"%s\", \"status\": %d, "
           "\"verdict\": \"%s\", \"max_abs_vs_f64\": %.6e, "
           "\"mean_abs_vs_f64\": %.6e, \"scores_ms_avg\": %.4f}%s\n",
           c.name, c.desc, status, verdict, (float)max_abs, (float)mean_abs, (float)ms,
           ci == n_combos - 1 ? "" : ",");
    fprintf(stderr, "combo %-22s %-14s status=%3d max_abs=%.3e ms=%.4f\n",
            c.name, verdict, status, (float)max_abs, (float)ms);
  }
  printf(" ],\n");
  printf(" \"pipelines\": [\n");
  // v1 full pipeline
  {
    int status = pipeline_v1(handle, stream, d_q, d_k, d_v, d_out,
                             d_logits_bf16);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_out(qkv_elems);
    double v1_vs_ref = -1.0, v1_ms = -1.0;
    if (status == 0) {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, qkv_elems * 2,
                            cudaMemcpyDeviceToHost));
      double mx = 0.0;
      for (size_t i = 0; i < qkv_elems; ++i) {
        double d = fabs((double)__bfloat162float(h_out[i]) -
                        (double)__bfloat162float(ref_out[i]));
        if (d > mx) mx = d;
      }
      v1_vs_ref = mx;
      cudaEvent_t t0, t1;
      CUDA_CHECK(cudaEventCreate(&t0));
      CUDA_CHECK(cudaEventCreate(&t1));
      for (int i = 0; i < 5; ++i)
        pipeline_v1(handle, stream, d_q, d_k, d_v, d_out, d_logits_bf16);
      CUDA_CHECK(cudaEventRecord(t0, stream));
      for (int i = 0; i < 50; ++i)
        pipeline_v1(handle, stream, d_q, d_k, d_v, d_out, d_logits_bf16);
      CUDA_CHECK(cudaEventRecord(t1, stream));
      CUDA_CHECK(cudaEventSynchronize(t1));
      float msf = 0.0f;
      cudaEventElapsedTime(&msf, t0, t1);
      v1_ms = msf / 50.0;
      cudaEventDestroy(t0);
      cudaEventDestroy(t1);
    }
    printf("  {\"name\": \"v1_full\", \"status\": %d, "
           "\"max_abs_vs_static_emul\": %.6e, \"ms_avg\": %.4f},\n",
           status, (float)v1_vs_ref, (float)v1_ms);
    fprintf(stderr, "pipeline v1  status=%d max_abs_vs_static_emul=%.3e "
            "ms=%.4f\n", status, (float)v1_vs_ref, (float)v1_ms);
  }
  // v2a full pipeline + cross-path vs v1
  {
    int status = pipeline_v2a(handle, stream, d_q, d_k, d_v, d_out,
                              d_logits_f32, d_probs_bf16);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_v2a(qkv_elems), h_v1(qkv_elems);
    double v2a_vs_ref = -1.0, v2a_ms = -1.0, cross = -1.0;
    if (status == 0) {
      CUDA_CHECK(cudaMemcpy(h_v2a.data(), d_out, qkv_elems * 2,
                            cudaMemcpyDeviceToHost));
      // rerun v1 for the cross-path comparison
      int s1 = pipeline_v1(handle, stream, d_q, d_k, d_v, d_out,
                           d_logits_bf16);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (s1 == 0) {
        CUDA_CHECK(cudaMemcpy(h_v1.data(), d_out, qkv_elems * 2,
                              cudaMemcpyDeviceToHost));
        double mx = 0.0;
        for (size_t i = 0; i < qkv_elems; ++i) {
          double d = fabs((double)__bfloat162float(h_v2a[i]) -
                          (double)__bfloat162float(h_v1[i]));
          if (d > mx) mx = d;
        }
        cross = mx;
      }
      double mx = 0.0;
      for (size_t i = 0; i < qkv_elems; ++i) {
        double d = fabs((double)__bfloat162float(h_v2a[i]) -
                        (double)__bfloat162float(ref_out[i]));
        if (d > mx) mx = d;
      }
      v2a_vs_ref = mx;
      cudaEvent_t t0, t1;
      CUDA_CHECK(cudaEventCreate(&t0));
      CUDA_CHECK(cudaEventCreate(&t1));
      for (int i = 0; i < 5; ++i)
        pipeline_v2a(handle, stream, d_q, d_k, d_v, d_out, d_logits_f32,
                     d_probs_bf16);
      CUDA_CHECK(cudaEventRecord(t0, stream));
      for (int i = 0; i < 50; ++i)
        pipeline_v2a(handle, stream, d_q, d_k, d_v, d_out, d_logits_f32,
                     d_probs_bf16);
      CUDA_CHECK(cudaEventRecord(t1, stream));
      CUDA_CHECK(cudaEventSynchronize(t1));
      float msf = 0.0f;
      cudaEventElapsedTime(&msf, t0, t1);
      v2a_ms = msf / 50.0;
      cudaEventDestroy(t0);
      cudaEventDestroy(t1);
    }
    printf("  {\"name\": \"v2a_full\", \"status\": %d, "
           "\"max_abs_vs_static_emul\": %.6e, \"cross_vs_v1\": %.6e, "
           "\"ms_avg\": %.4f}\n",
           status, (float)v2a_vs_ref, (float)cross, (float)v2a_ms);
    fprintf(stderr, "pipeline v2a status=%d max_abs_vs_static_emul=%.3e "
            "cross_vs_v1=%.3e ms=%.4f\n", status, (float)v2a_vs_ref, (float)cross, (float)v2a_ms);
  }
  printf(" ]\n}\n");
  fprintf(stderr, "STAGE9-MICROPROBE-DONE\n");
  return 0;
}
