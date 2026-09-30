# H3-v2 V2-B 失败分析（runbook §21/§37 决策依据）

> Stage9 PHASE E 结论文档。所有数字来自实测产物（见文末索引）。

## 1. 结论

**V2-B（全 FP32 attention 内部 + cuBLAS 分解）H10/T10 模型级 correctness FAIL**：

```text
V2-B vs baseline golden : max_abs 0.01855469  (> 0.01 阈值)  cosine 0.999958
V2-B vs H2 golden       : max_abs 0.01660156
V2-B vs 旧 H3-v1        : max_abs 0.00976562
```

同时：
- **kill-switch（独立进程，env 先于 import）输出与 baseline golden 位级一致（max_abs 0.0）**
  —— V2-B wheel 的 static 路径与 H2 kill-switch 语义完好，0.0186 完全来自 V2-B 路由。
- 逐层 kernel 级（真实捕获输入）：V2-B vs static **worst 7.812e-3（≈1 输出 ulp），worst
  cosine 0.9999999986**，static 7.47ms → V2-B 0.324ms/层（23×）。

## 2. 为什么逐层 ~1 ulp 的差异被放大到 0.0186

### 2.1 误差结构（elementwise，vs baseline golden）

```text
误差元素集中在 action dim=1 列、horizon h=5..9，随 h 平滑递增：
(h,d)    e_h2      e_v1      e_v2b    ratio v2b/v1
(9,1)   0.00195   0.02832   0.01855   0.655
(8,1)   0.00098   0.02344   0.01660   0.708
(7,1)   0.00049   0.01953   0.01367   0.700
(6,1)   0.00000   0.01367   0.00928   0.679
(5,1)   0.00000   0.00854   0.00537   0.629
cos(e_v2b, e_v1) = 0.9717    |e_v2b|/|e_v1| = 0.694
```

V2-B 的误差是 v1 误差的 **0.66 倍、同元素、同符号**（cos 0.97）——两者的扰动落在
同一敏感方向上。

### 2.2 机制定案：单层瞬时放大 + 平台区（实测，非假说）

对同一固定 H10/T10 输入存在两套完整调用序列捕获（H2 static wheel 的
`02_microprobe/captured/` 与 V2-B debug wheel 的
`05_correctness_h10_t10/eager_dumps/`，各 54 次调用）。逐层对比真实推理段
（idx 27..53，见 `02_microprobe/H3V2_COMPOUNDING_DRIFT.json`）：

```text
layer  in_q rel drift   说明
  0    0.000e+00 (bit)   首层输入位级一致（上游相同）
       out 8.934e-06     首层输出 = 1 ulp（与 kernel A/B 实测吻合）
  1    1.836e-03         单层瞬时放大 ~206×（out_proj/MLP/LN 通路）
  2    1.598e-02         两层后已达 1.6e-2
  3+   2.7e-02 → 6.8e-02 之后 ~1.16×/层缓增，稳定在 5-7e-2 平台
  26   6.780e-02         tower 输出漂移 ~6e-2 → action 误差 0.0186
```

**结论：不是缓慢复合（不是 27 层 ×1.6 的累积），而是网络对该输入的
vision 通路存在 ~200× 的瞬时增益 + ~6e-2 的响应平台。** 任何非位级的
vision MHA 实现都会落在这个平台：
- v1（逐层 6.6e-5 rel）→ action 0.0283
- V2-B（逐层 ~1e-5 rel）→ action 0.0186
- 两者误差同元素、同方向（cos 0.97），比值 0.66 —— 同一平台上的量级差

H2 对照：其扰动在 LLM/MQA 侧（逐层 ~3e-6 相对），端到端仅 0.0039 —— 该输入的
敏感方向是 **vision 路径特有** 的（与 Stage8 根因结论一致）。


### 2.3 为什么无法进一步修复

V2-B 已消除全部已定位的精度缺陷（审计 §11 的两次 BF16 round-trip：logits 存储、
probs 存储）。剩余逐层差异的来源是 **cuBLAS GEMM 的 FP32 累加顺序与 static 内核
不同**（→ pre-round 值相差 ~1e-6 相对 → 输出 BF16 存储时舍入平局翻转 → 每层 ≥0 个
1-ulp 差异）。这不是"缺陷"而是"另一种合法的 FP32 计算"：
- 要把逐层差异降到 0，必须与 static 内核 **按位一致** —— 即复刻其 warp-sum 顺序，
  等于放弃 cuBLAS、放弃加速（H3 的全部收益来源）；
- max_abs 是 MAX 度量：只要最大元素发生平局翻转，逐层 max_abs 就 ≥1 ulp，
  与翻转率无关 —— 无法通过"更接近"来连续地降低该度量。

## 3. 排除性检查（全部通过）

1. **kill-switch（独立进程，env 先于 import）**：输出与 baseline golden
   **位级一致（max_abs 0.0）** —— V2-B wheel 的 static 路径与 H2 kill-switch
   语义完好，0.0186 完全来自 V2-B 路由。
   （注：run_correctness.py 里的进程内 kill-switch 检查无效——图回放缓存了
   capture 时的路由，env 改变后输出完全相同；独立进程复测才是有效证据。）
2. **eager vs graph-replay**：v2b_debug wheel（V2-B + dump，dump 内
   cudaDeviceSynchronize 使图捕获失效 → 设计好的 eager 回退）的 eager 输出与
   干净 V2-B wheel 的图回放输出**位级一致（max_abs 0.0）**，且 eager vs
   baseline 同为 0.0185546875 —— 图路径忠实，无捕获伪影。
3. **漂移链（决定性）**：见 §2.2 —— 首层输入位级一致、首层输出 1 ulp、
   单层瞬时放大 ~206×、平台 5-7e-2。0.0186 是 V2-B 在该输入上的真实、
   本征的模型级误差。

## 4. §37 决策

- V2-A：经 §12 仿真评估 FAIL（逐层 worst 6.25e-2 ≈ v1），未实体构建；
- V2-B：实体实现 + 逐层验证 + 模型级验证 FAIL（0.0186 > 0.01）；
- 剩余误差非可移除精度缺陷（见 §2.3）→ **满足 runbook §37 停止条件**：
  停止 Stage9 候选迭代，恢复 RP0，正式最优版本保持 **H2**。
- 后续门槛（T49 correctness/benchmark、Smoke10、Smoke50）以 H10/T10 PASS 为前提
  （§28/§31），H3-v2 全部不执行；RP1 不建立（§27：FAIL 禁止 validated 恢复点）。

## 5. 证据索引

| 证据 | 路径 |
|---|---|
| 审计（11 dtype 问题） | `01_evidence/H3_V1_ROOT_CAUSE_AUDIT.md` |
| 真实数据逐层分解 | `02_microprobe/H3_V1_ERROR_DECOMPOSITION.{json,md}` |
| CoreX GEMM 组合 microprobe | `02_microprobe/cublas_fp32_logits_probe.{json,log,cu}` |
| 捕获（真实 vision Q/K/V/out） | `02_microprobe/captured/`（216 bin + capture_run.log） |
| probe wheel 位级验证 | `02_microprobe/probe_validation.json` |
| **漂移链（机制定案）** | `02_microprobe/H3V2_COMPOUNDING_DRIFT.json` + `compounding_drift_proof.py` |
| V2-B 源码 + patch | `03_h3v2_source/v2b/`（pre/post/h3v2b.patch 326 行） |
| v2b_debug（dump 判别 build） | `03_h3v2_source/v2b_debug/`（pre/post/v2b_debug.diff 72 行 + build.log） |
| V2-B 构建 | `04_build/v2b/`（build.log、wheel_sha256 50896309…、binary/） |
| 逐层 kernel A/B（真实数据） | `04_build/v2b/kernel_ab_real.{json,log}` |
| 模型级 correctness（FAIL） | `05_correctness_h10_t10/h3v2_correctness_h10_t10.json` + `.npz` |
| kill-switch 独立进程证明 | `05_correctness_h10_t10/killswitch_fresh_process.{json,log,py}` |
| eager vs replay 排除 | `05_correctness_h10_t10/eager_vs_replay.{json,log,py}` + `eager_dumps/` |
| RP0 恢复 + 恢复后 H2 sanity | `restore_points/`（restore_rp0_h2.sh、post_restore_h2_sanity.{json,log,py}） |
