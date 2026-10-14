# Stage11A 任务2 — 官方 One-Step Warm-Start 只读技术审计（2026-10-13）

## 0. 官方文档核验

- 官方地址 `raw.githubusercontent.com/infinigence/ApxInf/main/doc/run_warmstart_with_onestep.md`
  **访问成功**（本次环境可通 GitHub）。
- 本地副本 `ApxInf-main/ApxInf-main/doc/run_warmstart_with_onestep.md` 与官方内容
  逐项一致（标题、算法描述、代码路径清单、Orin BF16 与 Thor FP8 结果），
  **本地副本即为官方文档**，无需标注"待官方核验"。

## 1. 官方 Warm-Start 源码、接口与算法

算法（官方文档 + 源码核实）：
- Shifted action cache：每次 replan 缓存上一模型域动作块，按 replan 步长左移
- Tail repeat：尾部用上一块最后动作重复填充
- Noise blend：`x_init = alpha·shifted + (1-alpha)·ε`，默认 alpha=0.5
- Partial flow：从 `t_start = 1 - alpha` 起去噪（默认 0.5）
- One-step：`--warm-start` 且未显式给 `--num-flow-steps` 时设为 1

代码路径（全部在本地仓库逐行核实）：
- `crates/apxinf-model/src/pi05/config.rs` L63-91：字段+默认（steps=10/start=1.0）；
  L449-460 校验 steps≠0、start∈(0,1]
- `crates/apxinf-model/src/pi05/model/model.rs` L44-46（bf16）：`time = flow_start_time·(1 − step/N)`，
  加载期一次性上传时间嵌入；fp8/int8 同式
- `crates/apxinf-model/src/pi05/model/mod.rs` L136/L171：`dt = −flow_start_time/N`；
  步数一致性校验 L128-134/L163-169
- `crates/apxinf-py/src/lib.rs` L478：`ModelRunner.load(..., num_flow_steps, flow_start_time)`；
  L528 强制 `config.validate()`
- `python/apxinf/apxinf/policies/impls/pi05.py` L350/L490-491：转发；infer 返回
  `normalized_actions`（L857-863，始终返回）
- `scripts/eval_libero.py`：`--warm-start` / `--warm-start-alpha 0.5` /
  `--flow-start-time`；cache 逻辑 L702-767

## 2. 当前 H3-v1 Rust ModelRunner 是否支持 flow_start_time

**支持，且无需任何改动。** 冻结 wheel `cf5adaa5` 的 `.pyi` 已暴露
`flow_start_time` 参数（L45/60）；构建源 `build_ws/ApxInf` 的 `config.rs`
与生产树逐字节一致（`9c9568e3…`，含 10 处 flow_start_time）。
即冻结 H3-v1 二进制已具备部分流运行时能力。

## 3. PyO3 / Python API 传入初始噪声或动作缓存

**支持。** `infer_rgb`（lib.rs L870-879）与 `_infer_patches`（L672-680）均接受
`noise: Option<[H,32] f32>`（形状校验 L246-259）；返回值为**模型域归一化
动作 [H,32]**（非裁剪 [H,7]），正好就是 warm-start 缓存所需对象。
Python 侧 `Pi05Policy.infer(observation, noise=...)` 返回 dict 含
`normalized_actions` [H,32]。获取/保存 [H,32] 归一化动作 → 已是现成接口。

## 4. CUDA Graph 与新单步 Flow 形状

- Graph 捕获为**首次 infer 按 InferenceSpec 惰性捕获并缓存**
  （runner.rs L500-511），加载期不重捕获；
- time embeddings 按 (num_flow_steps, flow_start_time) 在模型构建时一次上传；
- N=1 只是捕获节点更少，无新机制；步数一致性有运行时校验；workspace 按步数线性分配；
- **MRC-V100 上 N=1 捕获尚未实测**（列为 11B 首验项，非阻塞风险）。
- 结论：换 N=1 需要新 ModelRunner 实例（新 load 参数），不需要改捕获框架。

## 5. 共享 WebSocket 服务中的 episode 缓存隔离

**当前不支持，这是唯一实质差距：**
- `python/apxinf/apxinf/serving/websocket.py` L89：handler 调
  `policy.infer(observation)` 不传 noise；wire_response（L37-49）只回传
  `actions` + `policy_timing`，模块注释明确 "normalized_actions / noise
  stay in-process"
- `eval_libero.py` L528-529：websocket 后端收到 noise 直接
  `RuntimeError("warm-start noise requires --backend in-process")`
- 官方文档的 warm-start 评测均为 `--backend in-process`

隔离性设计要点（缓存本无服务端状态）：`previous_normalized_chunk` 是
`run_episode` 的局部变量（L702），每个 episode 自动重置、episode 间天然隔离；
服务端只需做到"每请求独立接受 noise 并返回 normalized_actions"即可保持
无状态，不存在跨连接污染面。多 worker 并发下每请求自带 noise，隔离由
请求粒度保证。

## 6. CoreX 4.4.0 兼容性

- Warm-start 为纯调度层改动（时间网格/dt/步数），**不引入新算子、新内核**；
- CoreX 构建路径（root Cargo.toml `corex` feature）在 build.rs L135-138
  early-return 走 `build_corex()`，白名单 6 个 adapter，**不读取
  APXINF_CUDA_ARCH、不含 CUTLASS/FA2**；
- 官方文档中的 `APXINF_CUDA_ARCH=sm_87`、CUDA 12.6 路径为 NVIDIA Orin/Thor
  环境参数，**不得复制到本环境**（本任务限制已遵守）；
- 无 CoreX 4.4.0 不兼容项。

## 7. 公平对照设计（H3 10-step / H3 1-step 无暖 / H3 1-step 暖）

三臂共用：冻结 wheel `cf5adaa5`、同一 checkpoint/norm_stats、LIBERO-10、
seed=7、H=10、replan=5、BF16、views=2、max_steps=520、同账本协议：

| 臂 | CLI（eval_libero.py） | 说明 |
|---|---|---|
| A. H3 10-step | 现有正式协议（已有 457/500，**不重跑**） | 基准 |
| B. H3 1-step 无暖 | `--num-flow-steps 1`（flow_start_time 默认 1.0） | 隔离"少步"变量 |
| C. H3 1-step 暖 | `--warm-start --warm-start-alpha 0.5`（自动 steps=1, start=0.5） | 官方配置 |

性能对照同步用 Stage10-L012 协议测 L0/L1/L2（注意 1-step 的 L0 语义变化：
flow 步数减少，需单独标注）。先各臂 Smoke50，合格后晋级 formal500。

## 8. 差距汇总（必须修改的文件）

| # | 差距 | 涉及文件 | 性质 |
|---|---|---|---|
| G1 | websocket 协议不支持 noise 入 / normalized_actions 出 | `python/apxinf/apxinf/serving/websocket.py`、`scripts/pi05_openpi_websocket_server.py`、`eval_libero.py` websocket 后端 | 纯增量的传输层扩展，不动计算路径 |
| G2 | server 启动参数缺 `--flow-start-time` | `scripts/pi05_openpi_websocket_server.py`（转发到 AutoPolicy/Pi05Policy） | 参数透传 |
| G3 | N=1 Graph 捕获在 MRC-V100 未实测 | 无代码改动；11B 冒烟验证 | 验证项 |

无 Rust/PyO3 层差距。选择项：也可直接用官方 in-process 后端跑 warm-start
评测（零改动），但与正式500轮的 websocket 协议不同构，结果可比性需标注。

**待官方核验项**：无（官方文档已取得并核实）。仅记录：若未来走 NVIDIA
路径构建 V100 需 arch 值（仓库无记录，本环境不适用）。
