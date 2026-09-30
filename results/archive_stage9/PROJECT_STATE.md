# PROJECT STATE — Stage9 归档时点（2026-09-30）

## CURRENT FORMAL PRODUCTION STATE

```text
H2 = ON
H3 = OFF
```

- Formal best: **H2**
- H10/T10: **329.37 ms**（L0 p50，vs baseline 626.46~626.68 ms ≈ 1.90×）
- H10/T49（真实 LIBERO 输入）: **336.82 ms**
- H3-v1: INVALID
- H3-v2: INVALID

## 生产树核验（本归档轮重新执行，只读）

| 项 | 结果 |
|---|---|
| `crates/apxinf-cuda/src/kernels/attention.rs` sha256 | `490a765c…` == RP0 记录 ✓ |
| 源码树 vs RP0 `live_tree.sha256`（13 文件） | 全部"成功" ✓ |
| 安装 wheel `.so` sha256 | `edca65afbe74…` == H2 官方 wheel ✓ |
| Stage9 结束时 H2 bitwise sanity（fixed H10/T10 vs H2 golden） | **bit_exact=True, max_abs 0.0**（`results/corex_stage9_h3v2/restore_points/post_restore_h2_sanity.json`） |

## LIBERO 状态

```text
Baseline500:  451/500 = 90.20%（H=10, replan=5, seed=7, BF16, views=2, norm_stats）
H2 Smoke10:   10/10 completed, 9 success, 0 infrastructure error
H2 Smoke50:   50/50 completed, 49 success, 1 policy failure, 0 infrastructure error
H2 formal500: NOT RUN YET
```

注意：Smoke50 的 98% 是小规模 observed rate，不能当作正式 LIBERO accuracy。

## NEXT OPTIMIZATION DIRECTION

```text
Bit-exact / static Vision MHA kernel optimization
（位级复刻 static 内核算术序的调度优化）

NOT:
more cuBLAS Vision MHA precision tuning
```

理由：H3-v2 已把 vision MHA 分解的全部 BF16 中间往返消除（kernel 级逐层仅 1 输出
ulp、23× 加速），模型级仍 0.0186 > 0.01 —— 该 H10/T10 输入的 vision 通路对任何
非位级实现存在 ~206× 单层瞬时放大 + 5e-2~7e-2 平台（实测漂移链，
`results/corex_stage9_h3v2/02_microprobe/H3V2_COMPOUNDING_DRIFT.json`）。
在 0.01 门下，cuBLAS 分解路线物理不可达；必须位级一致（详见
`docs/pi05_stage9_h3v2_optimization.md` §7）。

## 当前机器上的仓库布局

```text
/home/as/AsTestLog/han_afp/                  # 工作目录（非 git 仓库）
├── ApxInf-main/ApxInf-main/                 # ApxInf 源码树（当前 = H2 生产态）
├── docs/                                    # 全部技术文档（含 Stage8/Stage9 记录）
├── results/                                 # 全部实验产物（原始目录，未移动）
├── scripts/                                 # 正式 benchmark 脚本
├── pi05_model/                              # HF 模型仓库 clone（14.5GB，不入 Gitee）
└── release/pi05_mrcv100_corex/              # Gitee 仓库（origin: gitee.com:han-cheengyang/pi05-mrcv100-corex）
```
