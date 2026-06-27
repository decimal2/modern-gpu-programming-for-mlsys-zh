(chap_flash_attention)=
# Flash Attention 4

:::{admonition} 概览
:class: overview

- Attention 会运行两次 MMA，并在二者之间插入 softmax，因此它不能像 GEMM 那样只是重复同一个 MMA。
- 这个内核把第 I 部分的硬件 primitive（TMA、`tcgen05`、TMEM、barrier）和第 III 部分的 GEMM 技术组合起来，并加入 warp 角色、online-softmax rescaling、causal masking 和 GQA。
:::

Attention 是决定 transformer 能否实际跑起来的核心内核，也是我们到目前为止构建的所有内容终于必须协同工作的地方。为 GEMM 组装的每个部件都会延续到这里：TMA tile 移动、`tcgen05` MMA、TMEM、warpgroup register tile，以及显式 barrier。

挑战在于 attention 不是重复一个 MMA。它是两个 MMA，中间夹着真正的计算：online softmax、causal masking，以及让早期和后续 block 处在同一尺度上的 rescaling。

新的难点正出现在这个中间阶段。普通 matmul 只会累加到 accumulator；attention 必须在新的 key 和 value 流入时，回头重新缩放已经算出的结果。Softmax 本身也运行在两个 Tensor Core MMA 之间的 CUDA core 上，因此指数运算和逐行归约直接位于关键路径上。

这就是为什么 attention 优化很大一部分其实是 softmax 优化：重写 `exp`，并让 softmax 与 MMA 重叠，而不是停下来等待它。

本章的目标不是从头重新推导 Flash Attention。我们只保留足够的算法背景，让内核可读，然后把注意力放在真正新的部分：这个算法如何转化为 TIRx。

最清晰的切入方式，是跟踪单个 tile 在内核中的流动。`Q`、`K` 和 `V` 作为输入 tile 进入，从 GMEM 加载到 SMEM。Score MMA 将 `Q` 和 `K` 相乘，得到 TMEM 中的 score tile `S`。Softmax 将 `S` 转成 numerator tile `P`，value MMA 再把 `P` 和 `V` 组合起来，更新输出 accumulator `O`。

到目前为止，这看起来像是两个 matmul 粘在一起，但这里有一个 GEMM 从未需要处理的转折：只要 running softmax maximum 发生变化，已经累加的 `O` 就突然处在错误的尺度上。它必须先被 rescale，下一次 value MMA 才能安全地累加进去。下面的章节会先追踪这条路径，然后再展示 TIRx 如何把每个阶段交给 warpgroup，并把这些阶段连接起来。

## 算法形状

在把 tile 放入内存之前，我们需要先理解这些 tile 服务的算法。对于一个 query block，Flash Attention 计算：

$$O = \text{softmax}(QK^{\top} / \sqrt{d})V$$

按字面理解，这个公式说的是先形成完整的 score 矩阵 `S = QKᵀ`，对它做 softmax，然后再乘以 `V`。这正是我们不能采用的方法，因为完整的 `S` 非常巨大。在 seq=4096 时，每个 head 大约有 16M 个元素，fp32 下约 64 MB，比 SMEM 或单个 128×512 的 TMEM 区域大好几个数量级。片上根本没有地方放它。Flash Attention 的答案是完全不 materialize `S`。相反，它以 block 为单位流式处理 `K/V`，并维护三个逐行 running state，用来概括到目前为止见过的所有内容：

- `row_max`：到目前为止见过的最大 score。
- `row_sum`：softmax 的 running denominator。
- `O`：running output accumulator。

Streaming update 让这些状态在新 block 到来时仍然正确。微妙之处在于，每处理一个 block，running max 都可能升高；一旦升高，所有基于旧 max 计算出的内容就处在错误的尺度上。因此在加入新的贡献之前，我们先把旧状态拉回到新的尺度：

```text
S = Q_block @ K_block.T
m_new = max(row_max, rowmax(S))
scale = exp((row_max - m_new) / sqrt(d))
P = exp((S - m_new) / sqrt(d))
row_sum = row_sum * scale + rowsum(P)
O = O * scale + P @ V_block
row_max = m_new
```

这里单个 `scale` 因子承担双重职责：它同时 rescale running denominator 和 running output，使早期 block 与后续 block 的贡献最终在同一尺度上度量。

上面的伪代码使用自然 `exp` 和显式 `/sqrt(d)`，因为这样最容易阅读，但内核采用了更便宜的路径。它把 `1/sqrt(d)` 和 `log2(e)` 合并成一个常量 `scale_log2 = log2(e)/sqrt(d)`，并使用硬件 `exp2` 在原始 score 上计算所有指数，利用恒等式 `exp(x/sqrt(d)) = exp2(x · scale_log2)`。动机很简单：在这类硬件上，`exp2` 比自然 `exp` 更快。

继续之前有一点值得明确：这里的 `P` *不是* 最终归一化后的 attention 矩阵。它只是当前 K/V block 的 softmax numerator。归一化被有意推迟，只有在最后一个 block 之后，内核才会写出 `O / row_sum`。

对于 TIRx 来说，知道算法计算什么只是一半。另一半是内核运行时 *每个 tile 位于哪里*，因为这决定了 layout 和 barrier 代码。`S`、`P` 和 `O` 都是 tile 值，并且各自有归宿：

- `S` 是 score tile。Score MMA 将它写入 TMEM。
- `P` 是 softmax numerator tile。Softmax 从 TMEM 读取 `S` 到寄存器，计算 `P = exp((S - m_new) / sqrt(d))`，再把 `P` 写回 TMEM。
- `O` 是 output accumulator tile。Value MMA 从 TMEM 读取 `P`、从 SMEM 读取 `V`，然后累加到 TMEM 中的 `O`。

前面强调过的 rescale 也是一个 tile 操作，而不是某种标量 bookkeeping：当 `row_max` 变化时，旧的 `O` 会从 TMEM 读出，在寄存器中相乘，再在下一次 value MMA 累加进去之前写回 TMEM。后续每一节都会遵循同样的结构：tile placement、hardware path，以及证明下一个 consumer 可以运行的 barrier。

## Tile-Primitive 图

有了 running state 及其归宿，我们就可以把算法展开成一串具体的 tile 移动。对于一个 K/V block，内核自上而下走过这条 tile 路径：

```text
Q, K, V in GMEM
  -> Q, K, V in SMEM        by TMA load
  -> S in TMEM              by score MMA: QK^T
  -> P in TMEM              by softmax numerator: TMEM -> RF -> TMEM
  -> O in TMEM              by value MMA: P V
  -> O in GMEM              by normalization, SMEM staging, and TMA store
```

与 GEMM 的差异归结为一行。GEMM 是一条重复的 MMA chain；FA4 有两个 MMA 阶段，中间夹着 softmax。后续几乎所有内容都是这个额外阶段带来的结果。

如果把这条短路径展开成显式的 producer-consumer 边，就得到完整图：

| 阶段 | Tile 移动或计算 | TIRx primitive | 硬件路径 |
|-------|--------------------------|----------------|---------------|
| Load Q/K/V | GMEM tiles -> SMEM tiles | `Tx.copy_async(..., dispatch="tma")` | TMA load |
| Score MMA | SMEM 中的 Q 和 SMEM 中的 K -> TMEM 中的 score tile `S` | `Tx.warp.gemm_async(..., dispatch="tcgen05")` | `tcgen05.mma` |
| Softmax read | TMEM 中的 `S` -> warpgroup register tile | `Tx.wg.copy_async(reg, tmem)` | `tcgen05.ld` |
| Softmax write | 寄存器中的 numerator tile `P` -> fp16 TMEM view | `Tx.copy_async(tmem_as_f16, reg)` | TMEM store，随后 `tcgen05.wait.st()` |
| Value MMA | TMEM 中的 `P` 和 SMEM 中的 V -> TMEM 中的 output accumulator `O` | `Tx.warp.gemm_async(..., dispatch="tcgen05")` | 带 TMEM operand 的 `tcgen05.mma` |
| Correction | TMEM 中的 `O` -> 寄存器 -> TMEM 中的 `O` | TMEM readback、register multiply、TMEM store | `tcgen05.ld` / TMEM store |
| Epilogue | TMEM 中的最终 `O` -> 寄存器 -> SMEM -> GMEM | TMEM readback、`Tx.copy`、TMA store | `tcgen05.ld` + TMA store |

新增的行是 softmax 和 correction。二者都会增加 TMEM -> register -> TMEM 流量，并且都在 score MMA 与 value MMA 之间制造额外的交接。

**请你的 agent 试试**：让它只追踪上面的短路径。对于每个箭头，说出 producer stage、consumer stage、source tile、destination tile 和 hardware path。然后问哪些箭头在 GEMM 章节中不存在。

## Warp 角色与作用域

数据路径确定之后，自然的下一个问题是每个阶段到底由谁运行。这里每个 CTA 有 4 个 warpgroup，总共 512 个线程；它们的划分依据不是接触哪份数据，而是 warpgroup 做的是 *哪类工作*：

- WG3 驱动硬件引擎：TMA load、MMA 和 TMA store。
- WG0、WG1 和 WG2 执行这些引擎调用之间的寄存器密集型数学：softmax、correction 和 epilogue。

准确的角色表如下：

| Owner | Role | 作用 |
|-------|------|--------------|
| WG3, warp 1 | TMA load | 将 Q、K 和 V tile 从 GMEM 加载到 SMEM |
| WG3, warp 0 | MMA | 发起 score MMA 和 value MMA |
| WG3, warp 2 | TMA store | 将最终 O tile 从 SMEM 存回 GMEM |
| WG0 | Q stage 0 的 Softmax | 从 TMEM 读取 S，计算 P，将 P 写入 TMEM |
| WG1 | Q stage 1 的 Softmax | 为第二个 Q pipeline stage 做同样的工作 |
| WG2 | Correction and epilogue | Rescale TMEM 中的 O，归一化，并 stage 输出 |

很容易把“两个 Q stage”误读成两个 attention head，但它们并不是。它们只是 Q pipeline 中的两个槽，WG0 拥有一个，WG1 拥有另一个，因此两个 Q tile 可以同时在途。这就是 softmax 工作出现两次的原因，一次在 WG0，一次在 WG1。

代码用符号坐标选出这些角色：

```python
wg_id = T.warpgroup_id([4])
warp_id = T.warp_id_in_wg([4])
```

阅读内核时，先找到角色分支。它会告诉你分支内嵌套的每个 tile primitive 归哪个团队所有。

- WG3 warp 1 启动 TMA load 命令。一个 elected lane 发起 copy，TMA engine 移动 tile。
- WG3 warp 0 发起 `tcgen05.mma` 指令。
- WG0 和 WG1 在完整 warpgroup 作用域下运行 softmax。
- WG2 在完整 warpgroup 作用域下运行 correction 和 epilogue 工作。

有一个不对称性会塑造整张 barrier 图：*每个* MMA，不论 score 还是 value，都只从 WG3 warp 0 发起。WG0 和 WG1 完全不发起 MMA。它们只消费 score tile、运行 softmax，并把 `P` 写回 TMEM。

这种分离正是 softmax 周围需要 barrier 的原因。`s_ready` 把 score tile 从 MMA warp 传给 softmax；`p_o_rescale` 传递 `P`，以及一个对 value MMA 来说安全的 `O` 槽，这个槽要么已经被 rescale，要么因为无需 rescale 而被释放。接下来本章会反复回到这两个名字。

## 阅读代码片段

本章的片段摘自 [`flash_attention4.py`](https://github.com/mlc-ai/tirx-kernels/blob/main/tirx_kernels/attention/flash_attention4.py)，因此它们不可避免地会引用到内核其他部分定义的名字。自解释的名字（`wg_id`、`warp_id`、`BLK_M`/`BLK_N`、`HEAD_DIM`、`kv_stage`、`SMEM_PIPE_DEPTH_*` / `TMEM_PIPE_DEPTH` 深度、`should_accumulate`，以及这里为 1 的 `CTA_GROUP`）会在首次需要时介绍。其余名字在下表中给出一行说明，这样当片段突然摆出陌生名字时，你有地方可查：

| 名称 | 含义 |
|------|---------|
| `q_stage`, `i_q` | Q pipeline stage，0 或 1，即哪个 Q tile slot（`SMEM_PIPE_DEPTH_Q = 2`）。在 WG0/WG1 softmax 内，warpgroup 自身的 `wg_id`（0 或 1）*就是*同一个 stage index，因此 `S_region[q_stage]`、`P_region[wg_id]` 和 `O_region[i_q]` 都选择同一个 Q stage |
| `MMA_N` | TMEM 列中的 score/output tile 宽度（128） |
| `MMA_K` | `P`/`V` 列中的 MMA inner-K step（16）；`K_SPLIT = 6 * MMA_K = 96` |
| `K_SPLIT` | value-MMA schedule 的 split point（见 *两个 MMA 阶段*）；第一次 value MMA 覆盖列 `0:K_SPLIT`（`6 * MMA_K = 96`） |
| `should_rescale` | WG2 的逐行标志：旧的 `O` 是否需要在下一次 value MMA 前 rescale（用 `any_sync` 在 warpgroup 内归约） |
| `rescale_threshold` | 小的 row-max 变化的跳过阈值；当前内核使用 `8.0`，被跳过的 rescale 会把 `acc_scale` 精确设为 `1.0` |
| `scale_log2` | 以 log2 单位表示的 softmax scale，`log2(e)/√d`，因此 `P = exp2((S - m) · scale_log2)` |
| `acc_scale` | softmax 通过 SMEM mailbox 传给 WG2 的逐行 rescale 因子 |
| `chunk_start`/`chunk_end`, `p_start`/`p_end` | 正在读取 / 写入的 32 宽 softmax chunk 的列范围 |

## 两个 MMA 阶段

对于每个流式 K/V tile，Flash Attention 运行两个 MMA 阶段，并由 softmax 连接二者：

```text
Q, K -> score MMA -> S
S    -> softmax   -> P
P, V -> value MMA -> O
```

可以把它看作连续三个 producer 组成的 pipeline。第一个 MMA 产生 attention score `S`，softmax 将 `S` 转为 numerator `P`，第二个 MMA 消费 `P` 来更新 output accumulator `O`。基于 `row_sum` 的归一化会推迟到 epilogue，等每个 K/V tile 都贡献完之后再做。

下面每个 tile op 都会得到与 GEMM 步骤中相同的 **scope / layout / dispatch** 卡片，并额外增加一行 **Handoff**，指出把 tile 传给下一个角色的 barrier。

计算代码从不直接使用原始 TMEM 列号。相反，内核把单个 TMEM allocation 切成按 stage 组织的 view（`S_region`、`P_region`、`O_region`），并按 pipeline stage 索引它们（`S_region[q_stage]`、`O_region[i_q]`、`P_region[i_q, 0:K_SPLIT]`）。这些 view 在 [TMEM 布局与复用](#tmem-layout-and-reuse) 小节中用 `T.TMEMStages` 定义；现在只需把每个 region 看作同一块物理 TMEM 的一个命名切片。

### 分数 MMA

两个阶段中的第一个是 score MMA，也就是开启每次 K/V 迭代的 matmul。它计算：

$$S = Q_{\text{block}}K_{\text{block}}^{\top}$$

并把 `128 x 128` 的 score tile 写入 TMEM：

```python
Tx.warp.gemm_async(
    S_region[q_stage],
    Q_smem[q_stage, 0:BLK_M, 0:HEAD_DIM],
    K_smem[kv_stage, 0:BLK_N, 0:HEAD_DIM],
    dispatch="tcgen05",
    cta_group=CTA_GROUP,
)
if T.ptx.elect_sync():
    s_ready.arrive(q_stage)
```

我们可以提出 GEMM 章节对每个 tile op 都问过的四个问题：谁运行它、tile 位于哪里、它如何 dispatch、它如何 hand off：

> **Tile-primitive 解读：Score MMA**
> - Scope：WG3 warp 0 发起它；一个 elected lane 在 `s_ready` 上 arrive。
> - Layout：SMEM 中的 Q、K → TMEM 中的 `S`（`S_region[q_stage]`）。
> - Dispatch：`tcgen05`。
> - Handoff：`s_ready`（→ softmax）。

在 `s_ready` 上 arrive 的单个 elected thread 就是整个 handoff。它宣布这个 score tile 已完成，softmax warpgroup 现在可以读取它。

### 两个 MMA 之间的 Softmax

两个 MMA 之间是 softmax，这个阶段把 score tile `S` 转成 numerator tile `P`。它的解读卡片是：

> **Tile-primitive 解读：Softmax**
> - Scope：WG0（Q stage 0）/ WG1（Q stage 1），完整 warpgroup。
> - Layout：TMEM 中的 `S` → 寄存器 → fp16 TMEM 中的 `P`（`P_region[wg_id]`）。
> - Dispatch：用 `tcgen05.ld` 读取，用 TMEM store 写入；中间在寄存器中做逐行数学。
> - Handoff：等待 `s_ready`；arrive `p_o_rescale`（前 96 列）和 `p_ready_2`（最后 32 列）。

这个阶段在 GEMM 中完全没有对应物。WG0/WG1 等待 score tile 通过 `s_ready` 到达，然后一次读取一个 register-sized chunk，从 TMEM 把它读出：

```python
Tx.copy_async(
    s_chunk[:, chunk_start : chunk_end],
    S_region[wg_id, chunk_start : chunk_end],
)
```

这是 warpgroup 作用域下的 TMEM-to-register tile read。现在 score 已经在寄存器中，softmax warpgroup 按顺序做三件事：

1. 计算 row max 和 row sum，
2. 计算 softmax numerator tile `P`，
3. 将 `P` 以 fp16 写回 TMEM。

最后一步如下：

```python
Tx.copy_async(
    P_region[wg_id, p_start : p_end],
    p_chunk[:, p_start : p_end],
)
```

既然我们刚刚已经在寄存器中算出了 `P`，为什么还要把 `P` 写回 TMEM？因为 value MMA 需要 `P` 作为一个 *tile operand*，而 MMA 不能把分散的 per-thread scalar register 当成矩阵读取。在这个内核中，`P` 的 MMA-readable 形式是 `P_region`，也就是 fp16 TMEM alias `tmem_as_f16` 上的一个 view。因此 writeback 不是多余的数据搬运；它把 `P` 放进了下一个 MMA 真正能够消费的唯一形态。

### Value MMA（值 MMA）

第二个阶段，也是结束每次 K/V 迭代的阶段，是 value MMA。它计算：

$$O = O + P_{\text{block}}V_{\text{block}}$$

等到这个 MMA 运行时，`O` 已经为当前 K/V block 进入了正确状态：第一个 block 时初始化，后续 block 时已经 rescale。因此这个 MMA 只需要累加。它与 GEMM 的不同之处在于 operand 的位置：A operand 是 TMEM 中的 `P`，B operand 是 SMEM 中的 `V`，accumulator `O` 也在 TMEM 中：

```python
# First sub-MMA: columns 0:K_SPLIT (the first 96 of P / rows of V).
Tx.warp.gemm_async(
    O_region[i_q],
    P_region[i_q, 0:K_SPLIT],
    V_smem[kv_stage, 0:K_SPLIT, 0:HEAD_DIM],
    transB=True,
    accum=should_accumulate,
    dispatch="tcgen05",
    cta_group=CTA_GROUP,
)
# The second sub-MMA (same form, accum=True, gated on p_ready_2) covers the
# remaining columns K_SPLIT:BLK_N.
```

> **Tile-primitive 解读：Value MMA**
> - Scope：WG3 warp 0。
> - Layout：TMEM 中的 `P` + SMEM 中的 V → TMEM 中的 `O`（`O_region[i_q]`）。
> - Dispatch：带 TMEM operand 的 `tcgen05`。
> - Handoff：等待 `p_o_rescale`、`p_ready_2`、`kv_load.full`；arrive `o_ready`（→ epilogue）。

这种 operand placement 是两个 MMA 在硬件上的差异：

- Score MMA 从 SMEM 读取两个 operand：Q 和 K。
- Value MMA 从 TMEM 读取一个 operand：`P`。
- Value MMA 从 SMEM 读取另一个 operand：V。
- 结果累加到 TMEM 中的 `O`。

`accum=should_accumulate` 标志实现了算法中的“初始化或相加”选择：它在 query block 的第一个 K/V tile 上为 false，在之后每个 tile 上为 true。

你可能还会注意到，value MMA 不是一次性运行，而是拆成 `96 + 32` 的 schedule：

1. Softmax 以四个 32 列 chunk 写入 `P`。
2. 前三个 chunk 一准备好，value MMA 就在 `P` 的前 96 列和 `V` 的对应行上启动。
3. 最后的 32 列等待 `p_ready_2`。
4. 第二个 MMA 消费最后这个 chunk 并完成 tile。

拆分的原因是保持 Tensor Core 忙碌。如果把 value MMA 当成单条指令运行，整个阶段都要停到四个 32 列 `P` chunk 全部完成指数运算并写入之后。通过立即对前三个 chunk 发起，内核把最后一个 chunk 的 `exp` 和 TMEM write 与已经在途的 96 宽 MMA 重叠起来，把原本的空闲时间转成有用工作。

(tmem-layout-and-reuse)=
## TMEM 布局与复用

`S`、`P` 和 `O` 都必须共享一个 `128 x 512` 的 TMEM allocation，而它们被打包进去的方式，正是 barrier 和 layout 在这个内核中不可分离的原因：

下图直接展示了这种打包：score slots、numerator slots 和 output slots 都共享同一个 TMEM allocation，因此 barrier protocol 使这种复用合法。

![TMEM 布局](../img/tmem_layout_v3.png)

这张图可读作一组 tile slot：

- Score slot 保存 `S = QK^T`。
- Numerator slot 保存 softmax exponentiation step 之后的 `P` tile。
- Output slot 保存 fp32 `O` accumulator。

它们不是独立 buffer。它们是 *同一个* allocation 的不同 region，而且这种共享不是风格选择，而是被迫如此。Q-pipeline depth 为 2 时，两个 `S` slot（2 × MMA_N = 256 列）和两个 `O` slot（2 × MMA_N = 256 列）已经占满了全部 512 个 fp32 列。没有剩余空间给 `P`，所以 `P` 只能通过更窄的 fp16 view alias 同一批字节。这样做之所以安全，唯一原因是每个 region 都严格在前一个 consumer 完成后才复用，而这个时序正由 barrier 保证。因此在 FA4 中，barrier 不只是 scheduling；它首先让 layout 本身变得合法。

这个 aliasing 技巧通过 `T.TMEMPool` 建立。内核先为 score 和 output accumulator 取一个 fp32 view（`tmem`），然后把 pool base 回退到 0，并在 *同一块* 物理字节上取第二个 fp16 view（`tmem_as_f16`）：

```python
tmem_pool = T.TMEMPool(pool, total_cols=N_COLS_TMEM, cta_group=CTA_GROUP, tmem_addr=tmem_addr)
tmem = tmem_pool.alloc((128, N_COLS_TMEM), "float32")
tmem_pool.move_base_to(0)
tmem_as_f16 = tmem_pool.alloc((128, N_COLS_TMEM * 2), "float16")
tmem_pool.commit()
```

因为 fp16 元素宽度只有一半，fp16 view 在同一批字节上暴露出两倍数量的可索引列，而这正是 `P` 所在的空间，也就是 fp32 layout 中没有余量的空间。有了这两个 view，内核用 `T.TMEMStages` 把 `S`、`P` 和 `O` slot 切成 staged region，使计算代码能按 pipeline stage 索引，而不必按原始列号索引：

```python
S_region = T.TMEMStages(tmem,        col_start=0,                       width=MMA_N, stages=SMEM_PIPE_DEPTH_Q, stride=MMA_N)
O_region = T.TMEMStages(tmem,        col_start=MMA_N * SMEM_PIPE_DEPTH_Q, width=MMA_N, stages=SMEM_PIPE_DEPTH_Q, stride=MMA_N)
P_region = T.TMEMStages(tmem_as_f16, col_start=MMA_N,                   width=BLK_N, stages=SMEM_PIPE_DEPTH_Q, stride=MMA_N * 2)
```

`P_region` stride 中的 `* 2` 是 aliasing 在代码中可见地泄露出来的唯一位置。`S_region` 和 `O_region` 以 fp32 `tmem` 列度量，而 `P_region` 以 fp16 `tmem_as_f16` 列度量，后者宽度只有一半，因此 stage 到 stage 的移动需要加倍 stride，才能落到同一批物理字节上。Region 一旦定义好，计算代码就保持干净：它写 `S_region[q_stage]`，读 `S_region[wg_id, ...]`，写 `P_region[wg_id, ...]`，并累加到 `O_region[i_q]`，从不直接触碰原始列索引。

**请你的 agent 试试**：让它解释这个 FA4 内核中的 fp32（`tmem`）和 fp16（`tmem_as_f16`）view。哪些物理 TMEM region 保存 `S`、`P` 和 `O`，为什么 `P_region` 的 stride 使用 `MMA_N * 2`？复用问题留到下一节：在 barrier 表之后，检查每个 region 复用前必须等哪些 consumer 完成。

## Barrier 如何连接角色

这是内核最难的部分，因此值得循序渐进地看。先从沿主计算路径移动数据的一小组 barrier 入手，把其他内容都当作之后可以查阅的 bookkeeping。Data-ready handoff 是：

| Handoff | 含义 |
|---------|---------|
| TMA load -> score/value MMA | Q、K 或 V 已到达 SMEM，可以供 MMA 使用 |
| score MMA -> softmax | `S` 已在 TMEM 中 ready |
| softmax/correction -> value MMA | `P` 已在 TMEM 中 ready，并且 `O` 可以安全 accumulation |
| value MMA -> epilogue | 最终 `O` 已在 TMEM 中 ready |
| epilogue -> TMA store | `O_smem` 已 ready，可以 store |

不在这个列表中的所有内容都是 pipeline bookkeeping：释放某个 SMEM、TMEM 或 staging buffer，使另一个角色可以复用它的 barrier。关键在于，不论 barrier 携带数据还是只做 bookkeeping，都可以用同一种方式阅读：把它当作 tile handoff。你要问谁 produced data，谁 consumes it，以及当二者都完成后哪个 buffer 变为 free。

下一张图把这些 handoff 折叠成两个 MMA 阶段的准确 readiness gate：score MMA 等待什么，以及 value MMA 必须等待哪些条件才能 accumulation。

![Flash Attention 4 MMA 输入门控](../img/flash_attention_main_handoff.png)

请把这张图读作一组正确性 gate，而不是 schedule。它回答的是“这个 MMA 发射之前必须满足什么”，而不说明时序。Score MMA 等待 SMEM 中的 Q 和 K，然后产生 `S`。Value MMA 同时等待三件事：SMEM 中的 V、来自 softmax 的 `P` tile，以及 WG2 已经释放或 rescale 的 `O` slot。Softmax 到 value 的 gate 被拆分，原因前面已经见过：一旦 `P` 的前 96 列到位，value MMA 就可以开始，而 `p_ready_2` 释放最后 32 列。

有一个 handoff 不符合 tile-readiness 模式：softmax 到 correction 的边。Softmax 并不是传递一个 tile，而是通过一个单槽 SMEM mailbox 向 WG2 传递单个标量（K/V 循环中的 `acc_scale`，或 epilogue 中最终的 `row_sum`）。由于这个槽在每次迭代中都会复用，因此必须用一对 `full`/`empty` barrier 保护它：

下图放大了这个 mailbox handshake，因此这一对 barrier 应该被读作 scalar producer-consumer channel，而不是 tile-ready gate。

![Flash Attention 4 Softmax Scale-Slot 握手](../img/flash_attention_softmax_correction.png)

把 `softmax_corr.full` 和 `softmax_corr.empty` 看作一对 producer-consumer：

1. Softmax 在复用 scale/sum slot 之前等待 `softmax_corr.empty`。
2. Softmax 将 `acc_scale` 或最终的 `row_sum` 写入该 slot。
3. Softmax 在 `softmax_corr.full` 上 arrive。
4. WG2 等待 `softmax_corr.full`，然后读取该 slot。
5. WG2 在 `softmax_corr.empty` 上 arrive。
6. Softmax warpgroup 可以在下一阶段复用该 slot。

需要谨慎区分 `softmax_corr.empty` 的含义和它不表示的内容。它只表示 WG2 已经消费了 scale/sum slot。它不说明 `P` 是否 ready，也绝对 *不是* 让 value MMA 启动的 gate。那个 gate 是 `p_o_rescale`，它在 `P` 的前 96 列已经写入且 `O` slot 可以安全 accumulation 时触发。混淆两者是产生错误结果的经典来源。

理解主路径后，完整 barrier 列表可作为参考：

| Barrier | Producer -> consumer | 什么变得安全 |
|---------|----------------------|-------------------|
| `q_load.full` | TMA load -> score MMA | Q SMEM tile 可以供 MMA 使用 |
| `q_load.empty` | 此 Q stage 的所有 score MMA -> TMA load | Q SMEM stage 可以被下一个任务复用 |
| `kv_load.full` | TMA load -> score/value MMA | K 或 V SMEM tile 可以供 MMA 使用 |
| `kv_load.empty` | score/value MMA -> TMA load | K/V SMEM stage 可以复用 |
| `s_ready` | score MMA -> softmax | S TMEM tile 可以被读取 |
| `p_o_rescale` | softmax + WG2 -> value MMA | P 的前 96 列已在 TMEM 中，并且 O slot 对 value MMA 安全 |
| `p_ready_2` | softmax -> value MMA | P 的最后四分之一已在 TMEM 中 |
| `o_ready` | value MMA -> epilogue | 最终 O accumulator 已 ready |
| `softmax_corr.full` | softmax -> WG2 | `acc_scale` 或最终 `row_sum` 已在 SMEM mailbox 中 ready |
| `softmax_corr.empty` | WG2 -> softmax | WG2 读取后，同一个 SMEM mailbox slot 可以复用 |
| `corr_epi.full` | epilogue -> TMA store | O_smem 已 ready，可以 store |
| `corr_epi.empty` | TMA store -> epilogue | O_smem stage 可以复用 |

和 GEMM 一样，你可以从 producer 是谁预测 barrier 的类型：

- TMA load 使用 `TMABar`，因为 TMA engine 会自行按字节计数完成。
- MMA completion 使用 `TCGen05Bar`，因为 `tcgen05.commit` 会 signal completion group。
- 纯 thread-to-thread handoff 使用 `MBarrier`，参与线程显式 arrive。

Softmax 到 value 的拆分 handoff 值得更仔细地看。它使用两个 gate：

- `p_o_rescale` 让 value MMA 在 `P` 的前 96 列已经写入且 `O` tile 可以安全 accumulation 时开始。
- `p_ready_2` 释放 `P` 的最后 32 列，对应上一节的 `96 + 32` value-MMA schedule。

第一个 K/V block 是简单情况。WG2 会预先 arrive `p_o_rescale`，因为这时还没有旧的 `O` tile 需要 rescale。

后续 block 必须更谨慎。WG2 只有在跳过了不必要的 rescale 或完成旧 `O` 的 rescale 之后，才会 arrive `p_o_rescale`。Skip test 有意保守：softmax 计算 log2-scaled delta `(m_old - m_new) * scale_log2`；如果这个值仍然大于 `-rescale_threshold`，说明新的 max 移动幅度还不足以值得 rescale，因此内核保留旧 max 并把 `acc_scale` 精确设为 1.0。只有更大的 max jump 才会走 `exp2` 路径，并要求 WG2 rescale `O`。

随后 WG2 用 `any_sync` 在 warpgroup 内归约 `should_rescale`。如果没有任何行需要更新，它就保持 `O` 不变。这个 skip 很重要，因为 rescaling `O` 是对整个 accumulator 做完整的 TMEM -> RF -> TMEM read-modify-write；当 threshold 逻辑已经把 `acc_scale` 保持为 1.0 时，这完全是浪费工作。

注意，所有新增 barrier 都聚集在一个地方。`s_ready`、`p_o_rescale`、`p_ready_2` 和 softmax/correction 对都围绕 softmax。它们存在的原因只有一个：score MMA 和 value MMA 不再相邻。寄存器数学、TMEM 重写和 output rescaling 现在插在二者之间，而每一步都需要自己的 handoff。

**请你的 agent 试试**：让它追踪一个 K/V block 如何经过 `s_ready`、`p_o_rescale`、`p_ready_2` 和 `o_ready`。对于每个 barrier，问谁 wait、谁 arrive、哪个 tile 变得可以安全读取，以及之后哪块 storage 可以复用。

## Pipelining 结构

Barrier 告诉我们角色消费 tile 之前必须有什么已经 *ready*。但它们没有告诉我们什么实际在 *并发* 运行，而这正是接下来要讨论的问题。二者确实不同：正确性 gate 可能在 producer 实际运行之前很久或之后很久才满足。

这里没有单一的 pipeline depth，因为不同 tile stream 以不同速率移动。因此内核为每个 stream 分别维护 ring：

- Q pipeline depth 2：一个 CTA 处理两个 Q stage。WG0 处理一个 stage，WG1 处理另一个。
- KV pipeline depth 3：K 和 V block 在 inner loop 中流动，同时同一批 Q stage 被复用。
- TMEM pipeline depth 2：每个 Q stage 有自己的 S/P/O TMEM slot，这些 slot 会在对应 barrier 触发后复用。

下图从正确性 gate 切换到 timeline view，展示一旦这些独立 ring 进入运行状态，哪些角色可以大致同时活跃。

![Flash Attention 4 Pipeline 结构](../img/flash_attention_pipeline_v2.png)

请把它读成 timeline，而不是 barrier graph。它展示的是哪些角色在大致同一时刻活跃；而前面的 barrier-flow 图则用于检查准确的 producer-consumer wait。二者合起来回答了本节开头提出的两个不同问题。

每一行都对应代码中的一个角色分支：

- WG3 warp 1 发起 TMA load。
- WG3 warp 0 发起 score MMA 和 value MMA。
- WG0 和 WG1 为两个 Q stage 运行 softmax。
- WG2 释放或 rescale `O`，随后归一化最终输出。
- WG3 warp 2 发起 TMA store。

从左到右跟随这张图，可以看到一个代表性的 pipeline wave。Load warp 从 `Q0`、`K[n-1]`、`Q1`、`V[n-1]` 开始，然后继续流式加载更低索引的 K/V block。MMA warp 发起最初的 score MMA 来产生 `S0` 和 `S1`，WG0/WG1 则把它们转为 `P0` 和 `P1`。

重要的是，MMA warp *不是* 先运行所有 score MMA，再运行所有 value MMA。一旦两个 Q stage 都 primed，它就交错发起两类操作：当前 `V` block 的 value MMA，然后下一个 `K` block 的 score MMA，如此继续：

```text
score Q0*K[n-1]
score Q1*K[n-1]
value P0*V[n-1]
score Q0*K[n-2]
value P1*V[n-1]
score Q1*K[n-2]
value P0*V[n-2]
...
```

这种交错正是图中 score、softmax、correction 和 value 各行相互重叠，而不是整齐顺序执行的原因。

WG2 行标为 `release / rescale`，两部分对应我们已经见过的两种情况。在第一个 K/V block 上，还没有旧的 `O`，所以 WG2 只参与让 value MMA 继续的 handoff；在后续 block 上，它可能在 value MMA 累加进去之前 rescale 旧的 `O`。Normalization 和 TMA store 只在 attention task 的最后一个 K/V block 之后发生一次。

没有单一 GEMM 风格的 pipeline 能描述 FA4，因为 Q、K/V 和 TMEM slot 都按独立 schedule 前进。TIRx 将这些 schedule 显式保留下来，作为独立的 tile buffer、`PipelineState` cursor 和 barrier phase，而不是把内核隐藏在一个 monolithic primitive 之后。代价是 moving parts 更多，但好处是复杂性保持可见且可检查。

## Rescaling 和 Writeback

Rescale 是必需的，不是可以删掉的优化。Online softmax 可能随着每个新 score tile 抬高逐行 maximum；一旦抬高，早期 block 累加得到的 `O` 就是按 *旧* maximum 缩放的。这会让早期每一项都大了一个 `exp(m_new - m_old)` 因子。跳过 correction 会使这些 block 权重过大，最终输出就是错误的。修复方式是一个 TMEM → registers → TMEM tile operation：

$$O_{\text{old}} \leftarrow O_{\text{old}} \cdot e^{(m_{\text{old}} - m_{\text{new}}) / \sqrt{d}}$$

这项工作分给两个角色。Softmax 计算逐行 scale，并把它放入 SMEM mailbox；WG2 等待 `softmax_corr.full`，从 TMEM 读出当前 `O`，乘以该 scale，再把 `O` 写回：

```python
RESCALE_TILE = T.meta_var(16)
o_row = T.wg_reg_tile(RESCALE_TILE)
Tx.copy_async(o_row, O_region[i_q, d_start : d_start + RESCALE_TILE])
Tx.mul(o_row, o_row, acc_scale)
Tx.copy_async(O_region[i_q, d_start : d_start + RESCALE_TILE], o_row)
T.ptx.tcgen05.wait.st()
```

值得强调的是，这是覆盖整个 `O` accumulator 的完整 TMEM → registers → TMEM tile operation，而不是一点标量 bookkeeping；它和其他阶段一样，也有同样的解读卡片：

> **Tile-primitive 解读：Correction（rescale）**
> - Scope：WG2，完整 warpgroup。
> - Layout：TMEM 中的 `O` → 寄存器 → TMEM 中的 `O`（`O_region[i_q]`）。
> - Dispatch：用 `tcgen05.ld` 读取，用 TMEM store 写入；中间做 register multiply。
> - Handoff：等待 `softmax_corr.full`；arrive `p_o_rescale`（→ value MMA）和 `softmax_corr.empty`（→ softmax）。

从头到尾追踪同步：

1. Softmax 将 scale value 写入 SMEM。
2. WG2 等待 `softmax_corr.full`。
3. WG2 rescale TMEM 中的 `O`。
4. WG2 在 `p_o_rescale` 上 arrive。
5. WG3 的 value MMA 现在可以消费 `P`，并累加到 rescaled `O` tile 中。

当 WG2 读完后，`softmax_corr.empty` 释放 SMEM slot，这就闭合了循环，使 softmax 能在下一次迭代中复用 mailbox。

K/V 循环结束后，WG2 从 correction 切换到 epilogue。它等待最终 `row_sum` 和 `o_ready`，从 TMEM 读取最终 `O`，乘以 `1 / row_sum`（也就是我们从一开始就推迟的归一化），cast 到 fp16，并写入 `O_smem`。随后 WG3 的 TMA store warp 把 `O_smem` 带回 GMEM。

对于计划扩展这个内核的人，有一个限制值得标出。它只计算 forward output，而训练 forward pass 通常还会存储 backward pass 需要的 log-sum-exp（LSE）。添加这一点时有一个尺度细节要注意：这个内核把 `row_max` 保持为 *原始、未缩放* 的 `QK^T` score 的最大值，而 `row_sum` 累加的是 `exp((S - row_max) / sqrt(d))`。因此在形成 natural-log LSE 时，必须把 `1/\sqrt{d}` 因子重新应用到 `row_max` 上：

$$\mathrm{LSE}_i = \log(\mathrm{row\_sum}_i) + \mathrm{row\_max}_i / \sqrt{d}$$

这个实现只输出 forward output，不写 LSE。

## 因果 Masking

Causal attention 增加了一个约束（一个 query 只能 attend 到其自身位置及之前的 key），内核用两种互补方式满足它：一种便宜，一种精确。

便宜的方式是完全跳过工作。许多 K/V block 完全位于对角线之上，对给定 Q block 没有任何贡献，因此 `get_n_block_max(...)` 会计算该 block 可能需要的最后一个 block，循环直接不加载也不计算剩余部分。

精确的方式处理跨过对角线的 block，其中一些列有效、一些列无效。这些 block 仍会运行 score MMA，但 softmax 会在指数运算前 mask 掉无效列。它为每一行根据该行的 query position 和 block offset 推导列上限，保留不超过该上限的列，并在寄存器中把超过它的每一列设为 `-inf`，使这些列既不贡献给 row max，也不贡献给 `exp2` numerator。

实现不是逐元素 branch，而是用 `mask_r2p(...)` 应用上限，将其变成整个 32 宽 score chunk 上的 bit mask，并一次性 mask 整个 chunk。完全位于对角线以下的 block 会保留所有列，不需要 mask。

从 tile-primitive 视角看，causal mode 完全没有改写数据路径。它只缩短 K/V trip count，并在位于寄存器中的 softmax 里、score MMA 与 `P` writeback 之间插入一个 masking step。

## GQA 支持

Grouped Query Attention 允许多个 query head 共享一个 K/V head。这节省了内存带宽，但也提出了一个打包问题：如何只保留一个 K/V tile，同时仍把多个 query head 送过它？内核的答案是一次性处理一整组 query head，让它们共同使用一个 scheduled `kv_head_idx`：

```python
GQA_RATIO = num_qo_heads // num_kv_heads
SEQ_Q_PER_TILE = BLK_M // GQA_RATIO
```

技巧在于重新解释 128 个 Q-tile 行。对于 `GQA_RATIO=4`，它们不再表示 128 个 sequence position；而是表示 32 个 sequence position 乘以 4 个 query head，打包在一起，让四个 head 都乘坐同一个 K/V tile。行解码如下：

```text
seq_pos = row // GQA_RATIO
q_head  = row % GQA_RATIO
```

Q load 用 3D view 表达这种打包。Source 是自然的 `Q[batch, seq, qo_head, dim]` 布局，而 destination 是 score MMA 稍后会作为扁平 `128 x HEAD_DIM` operand 读取的同一个 SMEM tile。这个 view 调和了二者，而且无需任何 copying：

```python
Q_smem_3d = Q_smem.view(SMEM_PIPE_DEPTH_Q, SEQ_Q_PER_TILE, GQA_RATIO, HEAD_DIM)
Tx.copy_async(
    Q_smem_3d[i_q, :, :, :],
    Q[batch_idx,
      m_start : m_start + SEQ_Q_PER_TILE,
      kv_head_idx * GQA_RATIO : (kv_head_idx + 1) * GQA_RATIO,
      :],
    **tma_copy_q,
)
```

K 和 V 从不在内存中展开，而这正是 GQA 的意义：`kv_head_idx` 的单个 K/V tile 被打包到 Q 行中的所有 `GQA_RATIO` 个 query head 复用。输出侧镜像输入侧，使用匹配的 3D view，在 epilogue 后把打包行存回 `O[batch, seq, qo_head, dim]`。

结果是，GQA 完全存在于 Q-load 和 O-store 边界。计算路径内部，score MMA 看到的仍是普通的 `128 x HEAD_DIM` Q tile，其余 tile-primitive 图完全不受影响。

## Tile 调度

Scheduler 的工作是把每个 CTA 映射到一个 `(batch, kv_head, m_block)` attention task，而正确策略取决于 masking 是否让这些 task 成本相等：

- Non-causal mode 使用 `FlashAttentionLinearScheduler`。每个 task 做同样多的工作，因此一个固定 CTA pool 按 `num_ctas` 前进，就足以均匀分配任务。
- Causal mode 使用 `FlashAttentionLPTScheduler`，因为 causal masking 让工作量极不均匀：靠近开头的 Q block 大约只 attend 一个 K/V block，而靠近末尾的 Q block 会 attend 全部 block。朴素划分会让某些 CTA 比其他 CTA 晚很多才结束，因此 longest-processing-time scheduler 会把重 block 前置，以拉平完成时间，同时仍为 L2 locality 保持相邻 batch/head task 聚在一起。

虽然两种 scheduler 不同，但它们暴露同一个 loop interface：

```python
while scheduler.valid():
    m_block_idx = scheduler.m_block_idx
    batch_idx = scheduler.batch_idx
    kv_head_idx = scheduler.head_idx
    # process one Q block against its K/V block range
    scheduler.next_tile()
```

唯一的行为差异在于 `next_tile()` 做什么：non-causal mode 中，它把 CTA 推进到另一个 task；causal mode 中，它在当前 task 后结束循环。无论哪种方式，这都纯粹是 scheduling decision：它选择 CTA 拥有 *哪个* attention tile，而不是选择这个 tile 如何计算。在循环内部，相同的局部 primitive 仍然运行：TMA load、score MMA、softmax、value MMA、correction、TMA store。

## 编译与验证

以上内容都是摘录；要把它们全部组合起来并实际运行内核，我们导入 `tirx-kernels` 中的真实实现，编译它，并用 torch reference 检查。完整内核位于 `tirx-kernels` 仓库的 [`flash_attention4.py`](https://github.com/mlc-ai/tirx-kernels/blob/main/tirx_kernels/attention/flash_attention4.py)，本章讲过的每个部件都组装在这个文件中。与 GEMM verify cell 有两点不同：Flash Attention 的入口更丰富（`get_flash_attention4_kernel`），并且它为内置 profiler 额外接受一个 `profiler_buf` 参数。这是整章需要运行的一个 cell：

```python
import torch
import torch.nn.functional as F
import tvm
from tirx_kernels.attention.flash_attention4 import (
    get_flash_attention4_kernel, PROFILER_BUFFER_SIZE)

B, S, Hq, Hkv, D = 1, 1024, 32, 8, 128   # GQA: 32 query heads share 8 KV heads
Q = torch.randn(B, S, Hq, D, dtype=torch.float16, device="cuda")
K = torch.randn(B, S, Hkv, D, dtype=torch.float16, device="cuda")
V = torch.randn(B, S, Hkv, D, dtype=torch.float16, device="cuda")
O = torch.empty(B, S, Hq, D, dtype=torch.float16, device="cuda")
prof = torch.zeros(PROFILER_BUFFER_SIZE, dtype=torch.uint64, device="cuda")

kernel = get_flash_attention4_kernel(B, S, S, Hq, Hkv, D, is_causal=False)
target = tvm.target.Target("cuda")
with target:
    ex = tvm.compile(tvm.IRModule({"main": kernel}), target=target, tir_pipeline="tirx")
ex.mod(Q, K, V, O, prof)   # ex.mod takes torch tensors directly, like every other chapter
torch.cuda.synchronize()

# torch reference; enable_gqa lets the 32 query heads share the 8 KV heads
qt, kt, vt = (x.transpose(1, 2).float() for x in (Q, K, V))
ref = F.scaled_dot_product_attention(qt, kt, vt, enable_gqa=True).transpose(1, 2).half()
torch.testing.assert_close(O, ref, rtol=1e-2, atol=1e-2)
print(f"FA4: B={B} S={S} Hq={Hq} Hkv={Hkv} D={D}, non-causal -> PASS")
```

**预期输出**：`... -> PASS`。内核以 fp32 累加 online softmax，但仍有几种不同近似使其结果不同于高精度 reference。包括输入和 operand 的 fp16 存储与舍入；基于 `exp2` 的 softmax 重写（把每个指数改写为 `scale_log2 = log2(e)/√d` 形式）；online-softmax 的重排和逐行 rescaling，它在 running scale 中按 block 累加，而不是一次性累加；最后还有 writeback 时对 `O` 的 fp16 cast。这里选用的 `rtol`/`atol` 与源内核自己的测试相同，用于同时覆盖所有这些因素相对 torch reference 的差异，而不只是 fp16 rounding 本身。因此，如果你在这里看到真正的失败，而不仅是临界的 near-miss，就应该把它看作指回 softmax 路径的路标：可能是漏掉了某个 `s_ready` / `p_o_rescale` / `p_ready_2` wait，或者 `row_max` / `row_sum` update 没有被 rescale step 正确应用。这些正是本章花大量篇幅讨论的 handoff。

## 与 GEMM 的差异

下表沿着变化的轴比较 FA4 与 GEMM：

| 方面 | GEMM | Flash Attention 4 |
|--------|------|-------------------|
| MMA phases | 一个重复的 MMA | score MMA 和 value MMA |
| MMAs 之间的工作 | 除 pipeline handoff 外没有 | online softmax、masking 和 O rescaling |
| Running state | 只有 accumulator | row max、row sum、O accumulator |
| Main intermediate | accumulator TMEM tile | S、P 和 O TMEM tile region |
| Warp roles | TMA producer、MMA consumer、writeback | TMA load、MMA、softmax、correction、TMA store |
| Barriers | 主要是 load/compute/writeback handoff | 额外的 score/softmax/value/correction handoff |
| Scheduling unit | output matrix tile | attention task：`(batch, kv_head, m_block)` |

这些差异都可以追溯到本章开头指出的结构变化：第二个 MMA，以及夹在两个 MMA 之间的 softmax。另一方面，底层 TIRx contract 完全没有改变：

- tile primitive 说明哪个 tile 在移动或计算，
- surrounding scope 说明哪些线程协作，
- layout 说明 tile 位于哪里，
- barrier 说明下一个角色何时可以消费它。

因此 FA4 比 GEMM 更难，不是因为它依赖不同硬件，而是因为 tile value 更多、它们之间的 handoff 更多。

## 练习

1. 与 GEMM 相比，FA4 的两个 MMA 阶段之间出现了什么新的 tile handoff？说出 producer、TMEM tile 和 consumer。
2. 为什么 softmax 要把 numerator tile `P` 写回 TMEM，而不是只把它保留在寄存器中供 value MMA 使用？
3. 选择 `p_o_rescale` 或 `p_ready_2`。这个 barrier 到底证明了什么？如果 value MMA 跳过这个 wait，会出什么问题？

**请你的 agent 试试**：选择一个未注释的 tile primitive，例如 epilogue `Tx.copy_async`、fp32 -> fp16 `Tx.cast`，或第二个 `gemm_pv` sub-MMA。让它给出 scope / layout / dispatch / handoff 卡片，然后用源代码中的 guard、allocation 和 wait 核对答案。
