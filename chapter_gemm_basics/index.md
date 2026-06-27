(chap_gemm_basics)=
# 构建分块 GEMM

:::{admonition} 概览
:class: overview

- 从 TIRx tile primitives 出发，从单个输出 tile 开始，构建一个正确的 tiled GEMM。
- Step 1 是单 tile GEMM，Step 2 加入 K-loop 累加，Step 3 在 CTA 之间做空间分块以覆盖完整矩阵。
- 正确性优先；性能是后面两章的任务。
:::

GEMM 是贯穿本书的核心工作负载。它位于线性层、attention 投影以及卷积之下，而这些操作占据了 GPU 的大部分时间。因此，一个 GEMM 只是正确，还是足够快，差别就是让芯片大部分时间闲置，还是把芯片推到饱和。

这个差距太大，不能一步跨过去。一个饱和的 kernel 会让你同时调试内存移动、累加、tiling 和 Tensor Core 调度，而且还没有可信的对象可供比较。更稳妥的路径是从能产生正确答案的最小 kernel 开始，然后一次只增加一个决策。

本章编写第一个正确的 tiled GEMM。前几章从抽象层面介绍了 TIRx 的 scope / layout / dispatch 模型；这里我们把它应用到真实 kernel 上。我们从一个 128 x 128 输出 tile 开始，然后把它扩展成能处理完整大小矩阵的 kernel，先加入 K 维累加，再加入跨多个 CTA 的空间 tiling。

这是三章 GEMM 优化路径中的第一章，这条路径会从头到尾推进同一个 GEMM。在本章中，我们构建一个正确的 tiled kernel 并到此为止。下一章（{ref}`chap_gemm_async`）会用 TMA 替换线程 copy，并通过 pipelining 将数据移动与计算重叠；{ref}`chap_gemm_advanced` 还会继续加入 warp specialization 和 CTA clusters。每一章都建立在前一章之上，所以 kernel 会逐步积累特性，而不是每次重新开始。

阅读每一步时，可以把它看作对同一个三项契约的编辑：哪个 **scope** 运行操作，operand tile 使用哪种 **layout**，以及由哪条 **dispatch** 路径执行。多数步骤只有一个主要变化，所以我们会用一个小卡片开头，点出这个变化，并标明为了安全复用需要哪些同步细节。Step 1 建立后续路径都会修改的基线。

## GEMM

GEMM 是稠密矩阵乘法，位于线性层、attention 投影和许多卷积实现之下，这也是快速 GEMM kernel 几乎处处都有回报的原因。本教程中的示例使用 $D = A B^{\top}$：

- $A$ 的形状为 $M \times K$。
- $B$ 的形状为 $N \times K$。
- $D$ 的形状为 $M \times N$。
- $D[m,n] = \sum_k A[m,k] \cdot B[n,k]$。

这里的转置不是我们额外选择执行的操作；它来自数据的存储方式。示例保留 $B$ 为 $N$ 行、每行长度为 $K$，这也是线性层权重通常采用的 layout，因此沿 $K$ 做 contraction 时自然读取的是 $B^{\top}$，无需重新排列。

在整个教程中，我们用 TFLOPS 吞吐量衡量 kernel，将每次 multiply-add 计为两个浮点操作，并除以 wall-clock time：

$$\text{TFLOPS} = \frac{2 \times M \times N \times K}{t_{\text{seconds}} \times 10^{12}}$$

### GEMM 数据路径

本教程中的每个优化都归结为数据位于何处以及如何移动，所以在写代码之前值得先把路径画清楚。Blackwell GEMM kernel 的核心只有两类活动：在不同 memory 之间移动 tile，以及在 tile 上计算。下图追踪一个 tile 从输入到输出途中接触到的每一级 memory：

![*Memory 数据流*](../img/memory_dataflow.png)

上图展示了基线路径，后续每个优化都会修改它，但不会替换它。请从左到右读：operand tile 先从 GMEM 移动到 SMEM；随后 `tcgen05.mma` 消费 SMEM operand 并把 accumulator 写入 TMEM；最后 epilogue 将 TMEM 读回 register，再把结果存到 GMEM。请记住这条链，因为下面每一步都会改变其中某一跳的 *发生方式*；但跳转本身不会改变。

## 优化路径

上面的朴素数据路径已经足够产生正确答案，但它会让大部分硬件闲置。本教程余下部分会一次加入一个 Blackwell 特性来缩小这个差距，每个特性都通过一个 TIRx tile primitive 表达。我们将依次走过这些特性：

- **TMA async movement** 通过 Blackwell 的硬件 copy 路径移动 GMEM <-> SMEM tile，并用 barrier 跟踪完成情况。
- **Software pipelining** 使用多个 SMEM stage，让下一个 K tile 的数据移动可以与当前 tile 上的 Tensor Core 计算重叠。
- **Persistent scheduling** 保持一个固定 CTA 池，每个 CTA 通过 tile scheduler 处理多个输出 tile，而不是每个 tile 启动一个 CTA。
- **Warp specialization** 将 producer、MMA consumer 和 writeback 角色拆分到不同 warpgroup。
- **CTA clusters** 让两个 CTA 在一个更大的 Blackwell MMA tile 上协作。
- **Multi-consumer execution** 使用多个 consumer warpgroup 同时计算 tile 的不同部分，提高计算密度。

---

(chap_single_tile)=
## Step 1: 顺序单 Tile GEMM

仍然走完整硬件路径的最简单 GEMM，是只计算一个输出 tile 的 GEMM。所以我们从这里开始。Step 1 计算一个 128 x 128 输出 tile，K = 64，小到不需要任何 loop，而数据路径的每个部分都正好出现一次。在没有重复结构时，我们可以先孤立地看清每一跳，再去推理 loop。

> **本步骤建立的内容：基线**
> - Scope：一个包含 128 个线程的 warpgroup 按顺序走完整路径，一个 stage 接一个 stage。
> - Layout：A 和 B tile 位于 SMEM，accumulator 位于 TMEM，结果通过 register 分段写出。
> - Dispatch：同步 `Tx.copy` 执行 load，`tcgen05` 执行 MMA。

### 单 Tile 数据流

基线契约固定后，下一件事是明确一个 tile 穿过它的顺序。第一个 kernel 会完整走一次核心 GEMM 数据路径，也就是数据流图中的同一条 GMEM -> SMEM -> TMEM -> registers -> GMEM 链，外面没有 loop。它分配工作 memory、加载 operand、计算乘积、写回结果，并完成清理：

1. **Allocate**：SMEM（pool allocator）、TMEM（`tcgen05.alloc`）、mbarrier
2. **Load**：全部 128 个线程协作把 A 和 B tile 从 GMEM copy 到 SMEM（同步 `Tx.copy`）
3. **Compute**：单个被选中的线程发出 `Tx.gemm_async` + `tcgen05.commit`；所有线程在 mbarrier 上等待
4. **Writeback**：Warpgroup 读取 TMEM → registers；每个线程将 fp32→fp16 并写入 GMEM
5. **Deallocate**：释放 TMEM

### 第一个 Kernel 的四个部分

完整 kernel 只有几十行，但拆开更容易消化。我们会按四部分阅读它（memory allocation、同步 load、MMA dispatch、writeback），然后再把它们组装成一个 kernel。途中出现的 API 名称，都是 Part II（{ref}`chap_tirx_primer`、{ref}`chap_tirx_layout_api`）介绍过的 TIRx tile-primitive 词汇。

**Memory allocation。** Kernel 首先为 operand 划出 shared memory，同时为 TMEM address 和 mbarrier 预留 slot：

```python
pool = T.SMEMPool()
tmem_addr = pool.alloc((1,), "uint32")           # TMEM address (4 bytes)
mma_bar = pool.alloc((1,), "uint64", align=8)    # mbarrier (8 bytes)
pool.move_base_to(1024)                           # Skip to offset 1024
Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)  # 128×64 fp16
Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)  # 128×64 fp16
pool.commit()
```

这里有两个细节值得停一下。`pool.move_base_to(1024)` 将 Asmem 和 Bsmem 推到 offset 1024，给上面的小 metadata 保留低地址区域，让较大的 operand tile 落在干净的边界上。`layout=A_layout` 则要求 `tma_shared_layout` 给出一个 swizzled SMEM placement，使 TMA 和 `tcgen05.mma` 都可以直接读取，这正是 Part II 所说的 layout-as-contract 义务。

**Synchronous load。** Buffer 准备好以后，operand 还必须进入 SMEM。在第一个版本中，我们让 CTA 自己的线程完成 copy：

```python
Tx.cta.copy(Asmem[:, :], A[:, :])
Tx.cta.copy(Bsmem[:, :], B[:, :])
T.cuda.cta_sync()
```

因为这里只有一个 tile（M=N=128, K=64），copy 整个 A 和 B 就是全部 load。`Tx.cta.copy(...)` 让 CTA 协作完成 copy，每个线程负责自己的一段数据。后面的 `T.cuda.cta_sync()` 有两个作用：等待所有线程完成，并发布它们对 shared-memory 的写入，这样后续 MMA 读取 `Asmem` 和 `Bsmem` 时看到的是完整 tile，而不是只填了一半的 buffer。这个由线程驱动的 copy 也是我们要替换的第一件事；下一章（{ref}`chap_gemm_async`）会把它换成 TMA。

**MMA dispatch。** Operand 已经位于 SMEM 后，我们可以发出 MMA，而且只从一个被选中的线程发出：

```python
if warp_id == 0:
    if T.ptx.elect_sync():
        Tx.gemm_async(tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                      accum=False, dispatch="tcgen05", cta_group=1)
        T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)
```

两层 guard 分两步把 issuer 缩小到一个线程。外层 `if warp_id == 0` 只保留 warpgroup 中的 warp 0，内层 `if T.ptx.elect_sync():` 再在该 warp 中选出一个 active lane。二者合起来只留下一个线程运行 `Tx.gemm_async` 和 `tcgen05.commit`。

这里需要说清楚单个线程意味着什么、不意味着什么，因为直觉读法容易误导。单个 issuing thread 并不意味着单线程乘法。计算仍然是完整的 tile-level MMA：硬件会针对 SMEM operand layout 和 TMEM accumulator layout 描述的 tile 执行协作乘法。关键在于 `Tx.gemm_async` 是一个 *tile operation*，不是一条硬件指令。K = 64 的 tile 比硬件 MMA K-atom（`MMA_K = 16`）更宽，所以这个 tile op 会 lower 成一小段沿 K 推进的原始 `tcgen05.mma` 指令序列，而 warpgroup 会协作驱动其中每一条。只有一个线程发出 tile op 的原因，是每条底层 `tcgen05.mma` 本身都是一个 *single-instruction* 协作 op：一次 launch 驱动这个 K-atom 的 tile MMA。如果 128 个线程都发出这段序列，同一份工作只会被 launch 128 次。最后，`accum=False` 标志告诉 MMA 覆写 TMEM destination，而不是加到其中；这里没有先前的 partial sum，所以这正是我们想要的。

**Writeback。** 乘积现在位于 TMEM，但 caller 希望它以 fp16 回到 GMEM。因此 epilogue 必须通过 register 把结果读下来，并在途中做 cast：

```python
Dreg = T.alloc_local((BLK_N,), acc_type)        # per-thread fp32 register row
Dreg_f16 = T.alloc_local((BLK_N,), d_type)      # same row, cast to fp16
Dreg_wg = Dreg.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
T.ptx.tcgen05.wait.ld()
Tx.cast(Dreg_f16[:], Dreg[:])
m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
Tx.copy(D[m_thr, n_st : n_st + BLK_N], Dreg_f16[:])
```

MMA 会在 TMEM 中留下一个 128 x 128 的 fp32 accumulator tile。fp32 是有意为之：GEMM 会沿 K 累加许多乘积，用更高精度保存 running sum 可以抑制本会累积起来的舍入误差。但 `D` 是 fp16，所以这些值不能直接写出。它们先落到 register，在那里缩窄成 fp16，然后才到达 GMEM。

两个 register buffer 角色不同。`Dreg` 是每线程一个 `BLK_N` 元素 buffer，而 `Dreg_wg` 是同一批 register 在某个选定 layout 下的 warpgroup-wide *view*：

```python
TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)])
```

这个 layout 将 tile 的第一维映射到 warpgroup 的线程上：thread 0 拥有 row 0，thread 1 拥有 row 1，如此直到 row 127。第二维留在每个线程自己的 register buffer 内，所以单个线程持有自己那一行的所有列。Warpgroup 中有 128 个线程，tile 中有 128 行，于是 128 x 128 输出恰好按每线程一行划分。

在这个 view 下读出 accumulator，正是 `Tx.wg.copy_async(Dreg_wg, tmem)` 做的事，并且它会 lower 到 Blackwell TMEM load 路径 `tcgen05.ld`。由于这个 load 是异步的，任何线程触碰 `Dreg` 之前都必须完成 `T.ptx.tcgen05.wait.ld()`；否则线程可能读到尚未被 load 填好的 register。

wait 返回后，每个线程私有的 `Dreg[:]` 持有其一个逻辑输出行的 fp32 值。线程把这些值缩窄到 `Dreg_f16` 中，计算自己负责的 global row，

```python
m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
```

然后写入 `D[m_thr, n_st:n_st + BLK_N]`。四个 warp 对行做清晰分区：warp 0 写 rows 0-31，warp 1 写 rows 32-63，warp 2 写 rows 64-95，warp 3 写 rows 96-127。

### 完整 Kernel

现在把四个部分缝合成一个可运行 kernel（M=N=128, K=64）。先是 imports：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
```

这个 kernel 包在后续步骤同样使用的 `hgemm_vX(M, N, K)` 风格中。Step 1 运行在 `M=N=128, K=64`，所以 launch 只包含一个输出 tile：

```python
def hgemm_v1(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    # MMA_M/MMA_N/MMA_K document the underlying hardware MMA tile; they are not
    # passed to gemm_async (which derives the MMA shape from the operand and
    # accumulator tiles), so the later steps omit them.
    MMA_M, MMA_N, MMA_K = 128, 128, 16

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        # Step 1 is a single-tile kernel: M = BLK_M and N = BLK_N, so the grid
        # is 1x1. Starting with a 1x1 grid keeps the per-CTA tile offsets
        # (m_st, n_st) trivially zero; Steps 3+ generalise this to larger M / N.
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])
        wg_id = T.warpgroup_id([1])      # single warpgroup, so wg_id is always 0 (unused below)
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])
    
        # --- SMEM allocation ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
        pool.commit()
    
        # --- Barrier + TMEM init (warp 0 only) ---
        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
            T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)
    
        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()
    
        tmem = T.decl_buffer(
            (128, 512), "float32", scope="tmem", allocated_addr=tmem_addr[0],
            layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)])
        )
    
        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)
        phase_mma: T.int32 = 0
    
        # --- Load: all threads copy global -> shared (synchronous).
        # With M=BLK_M and N=BLK_N the slices below cover the full matrices;
        # the slice form is kept so the diff to Step 3 (multi-tile) is minimal.
        Tx.cta.copy(Asmem[:, :], A[m_st:m_st + BLK_M, :])
        Tx.cta.copy(Bsmem[:, :], B[n_st:n_st + BLK_N, :])
        T.cuda.cta_sync()
    
        # --- Compute: single elected thread issues MMA ---
        if warp_id == 0:
            if T.ptx.elect_sync():
                Tx.gemm_async(
                    tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                    accum=False, dispatch="tcgen05", cta_group=1
                )
                T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)
    
        T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
    
        # --- Writeback: TMEM -> RF -> GMEM ---
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
        Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
        T.ptx.tcgen05.wait.ld()
        Tx.cast(Dreg_f16[:], Dreg[:])
        m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
        Tx.copy(D[m_thr, n_st : n_st + BLK_N], Dreg_f16[:])
    
        # --- Deallocate TMEM ---
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

后续每个 GEMM step 都以同样方式编译、运行并检查，所以我们只在这里完整列出一次脚手架，之后只展示 kernel。要运行后面的 step，把下面的 `hgemm_vX` 和对应 problem size 替换进去即可。有一个注意点值得记住：每个新的 Python session 只编译一个 step，尝试另一个 step 前请重启，因为这些示例复用内部名称，而 compiler 会持有 per-session state。

```python
import torch

target = tvm.target.Target("cuda")
device = torch.device('cuda')  # gpu(0)

M, N, K = 128, 128, 64
kernel = hgemm_v1(M, N, K)
with target:
    ex = tvm.compile(tvm.IRModule({"main": kernel}), target=target, tir_pipeline="tirx")

torch.cuda.empty_cache()
torch.cuda.synchronize()
A_tensor = torch.randn(M, K, dtype=torch.float16, device=device)
B_tensor = torch.randn(N, K, dtype=torch.float16, device=device)
D_tensor = torch.zeros(M, N, dtype=torch.float16, device=device)

# ex.mod(...) takes torch tensors directly, the same call form used in every chapter.
ex.mod(A_tensor, B_tensor, D_tensor)

D_ref = (A_tensor.float() @ B_tensor.float().T).half()
max_err = float((D_tensor - D_ref).abs().max())
print(f"Max error vs torch reference: {max_err:.6f}")
# Relative tolerance, like the warp-specialization and Flash Attention cells:
# output magnitude grows with K, so a fixed absolute bound would fail at larger K.
torch.testing.assert_close(D_tensor, D_ref, rtol=2e-2, atol=1e-2)
print("PASS")

# Optional timing for larger kernels.
ITERS = 10
for _ in range(3):
    ex.mod(A_tensor, B_tensor, D_tensor)
torch.cuda.synchronize()
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
start.record()
for _ in range(ITERS):
    ex.mod(A_tensor, B_tensor, D_tensor)
end.record()
torch.cuda.synchronize()
ms = start.elapsed_time(end) / ITERS
tflops = 2 * M * N * K / ms / 1e9
print(f"Performance: {ms:.3f} ms, {tflops:.1f} TFLOPS")
```

Steps 1 到 3 故意运行在较小规模（这里是 128×128，Step 3 是 256³），以便这些最初的 walkthrough 更容易跟上。{ref}`chap_gemm_advanced` 末尾的跨 step *End-to-End Result* 表采取相反做法：它在统一的 M=N=K=4096 大小下测量每个 step，包括这个 Step 1 算法，因此其 speedup ratio 可以直接比较。

### 单 Tile Kernel 的限制

这个 kernel 是正确的，这正是 Step 1 的全部目的，但它只在非常窄的设置下正确。下面四个限制是故意内置的，后续优化路径会逐一解除它们：

- 它只处理单个 K tile，所以无法对大的 K 做 contraction。
- 它只处理单个输出 tile，所以 M 和 N 被固定为 128。
- 它使用同步 GMEM -> SMEM copy，而不是 TMA。
- 它不重叠数据移动和计算，所以二者从不同时运行。

---

(chap_k_loop)=
## Step 2: K-Loop 累加

第一个要移除的限制也是最小的限制。Step 1 只能处理单个宽度为 64 的 K tile，但真实矩阵会在更大的 K 上做 contraction。在 Step 2 中，我们保留单个输出 tile，但允许 K 跨越许多宽度为 64 的 chunk。

想法很直接：每个 chunk 重复一次 load -> MMA -> wait 序列，并让每次 MMA 累加到同一个 TMEM slot 中。真正的工作其实在同步上。跨 iteration 复用一个 mbarrier 会引入本章第一个真正的正确性风险。如果代码跟踪了错误 phase，wait 可能在对应 MMA 真正结束 *之前* 返回，并悄悄破坏结果。下面的机制会准确展示它如何出错，以及如何避免。

> **本步骤改变的内容：Layout 复用**
> - Scope：不变，仍然是单个 warpgroup。
> - Layout/reuse：同一对 SMEM tile 和同一个 TMEM accumulator slot 会跨 K-loop 复用。不分配新 storage；operand tile 流过固定的一对 buffer，accumulator state 留在同一个 TMEM slot。
> - Synchronization：复用的 MMA barrier 必须在每个 K chunk 上推进正确 phase，否则后续 wait 可能观察到更早的一次完成。
> - Dispatch：不变。

### K-Loop 机制

Step 1 只在单个宽度为 64 的 K tile 上做 contraction；这里我们保留它的单个输出 tile，但让 K 按矩阵需要的长度运行。为了覆盖大于 64 的 K，我们按 `BLK_K=64` 的 chunk 遍历 K。每个 iteration 都把下一个 A 和 B 的 K-slice 加载到 SMEM，并发出 `Tx.gemm_async`。`accum` 标志把这些 chunk 缝合成一个 dot product：第一个 chunk 上 `accum=False` 初始化 TMEM accumulator，后续每个 chunk 上 `accum=True` 将该 chunk 的乘积加到已经位于 TMEM 的 running sum 中。

需要小心的是同步。我们为每次 MMA 完成复用同一个 mbarrier，安全复用的关键在于跟踪我们正在等待哪个 barrier phase。mbarrier 带有 1-bit phase，可以是 0 或 1，每次 expected arrival 到达时都会翻到另一个值。微妙之处在于 wait 条件本身：`try_wait(bar, phase)` 会阻塞，直到 barrier 的内部 phase *不同于* `phase` 参数。因此我们传入的参数必须命名我们期望离开的 phase，而不是等待到达的 phase：

| K iteration | wait 前的本地 `phase_mma` | `try_wait` 等待什么 | wait 后的本地更新 |
|---|---:|---|---:|
| 0 | 0 | barrier 翻到 1 | `phase_mma = 1` |
| 1 | 1 | barrier 翻到 0 | `phase_mma = 0` |
| 2 | 0 | barrier 翻到 1 | `phase_mma = 1` |

单行 `phase_mma ^= 1` 正是让这张表保持诚实的地方。删掉它后，第二个 iteration 仍然调用 `try_wait(bar, 0)`，但 barrier 在第一次 MMA 后已经翻到 phase 1，于是 wait 看到不匹配并立即返回，而第二次 MMA 尚未完成。随后 kernel 读取半计算的 accumulator，报告错误答案，却没有任何报错。这类 bug 能完美 compile 和运行，也正因如此，phase 翻转值得如此关注。

### 完整 Kernel

下面的完整 kernel 只是把 K-loop 和 phase 翻转合入 Step 1。imports 与之前相同：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
```

它包在 `hgemm_v2(M, N, K)` 中。grid 仍然是 `[1, 1]`，因为我们仍然只计算一个输出 tile；增长的只有它的 K 范围：

```python
def hgemm_v2(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])  # still one output tile (M=N=128)
        wg_id = T.warpgroup_id([1])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
        pool.commit()

        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
            T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)

        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
        (128, 512), "float32", scope="tmem", allocated_addr=tmem_addr[0],
        layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

        phase_mma: T.int32 = 0
        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)

        # === K-loop: iterate over K in chunks of BLK_K ===
        for i in T.serial(K_TILES):   # serial device loop (keeps the full-K A/B parameters correctly shaped)
            # Load the i-th K chunk
            Tx.cta.copy(Asmem[:, :], A[:, i*BLK_K:(i+1)*BLK_K])
            Tx.cta.copy(Bsmem[:, :], B[:, i*BLK_K:(i+1)*BLK_K])

            T.cuda.cta_sync()

            # MMA: accum=False for first tile, True for rest
            if warp_id == 0:
                if T.ptx.elect_sync():
                    Tx.gemm_async(tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                                  accum=(i != 0), dispatch="tcgen05", cta_group=1)
                    T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)

            # Wait for MMA, then flip phase
            T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_mma ^= 1

        # === Writeback (same as Step 1) ===
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))

        Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
        T.ptx.tcgen05.wait.ld()

        Tx.cast(Dreg_f16[:], Dreg[:])
        m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
        Tx.copy(D[m_thr, n_st : n_st + BLK_N], Dreg_f16[:])

        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

---

(chap_spatial_tiling)=
## Step 3: 空间 Tiling（Multi-CTA）

K-loop 处理了 contraction 维度，但 M 和 N 仍然固定在单个 128 x 128 tile 上。真实输出远大于一个 tile，所以 basic kernel 的最后一块是用许多 tile 同时覆盖 M 和 N。Step 3 启动一个 2D CTA grid，每个输出 tile 一个 CTA，让 GPU 并行计算所有 tile。示例使用 M=N=K=256，产生 2x2 的 tile grid，刚好足以让 indexing 不再平凡，又不会掩盖主要逻辑。

> **本步骤改变的内容：Scope**
> - Scope：一个 2D CTA grid，每个 CTA 拥有一个 128 x 128 输出 tile。
> - Layout：不变；在 CTA 内部，这仍然是与 Step 2 相同的 SMEM/TMEM/register 路径。
> - Dispatch：不变。

### Grid 映射

grid shape 直接来自 tiling：每个 128 x 128 输出 tile 一个 CTA，所以总共需要 `[M // BLK_M, N // BLK_N]` 个 CTA。相比 Step 2，唯一真正的新工作是教每个 CTA 识别矩阵中哪一片是 *它的* slice。

CTA `(bx, by)` 拥有下面的输出区域：

```text
D[bx * BLK_M : (bx + 1) * BLK_M,
  by * BLK_N : (by + 1) * BLK_N]
```

为了产生它，CTA 的 K-loop 会反复加载自己在 A 的 row band 和 B 的 column band 对应的 K-slice：

```text
A[bx * BLK_M : (bx + 1) * BLK_M, k : k + BLK_K]
B[by * BLK_N : (by + 1) * BLK_N, k : k + BLK_K]
```

这个 indexing 直接来自 `D = A @ B.T` 约定：`bx` 选择 A 和 D 的行，而 `by` 选择 B 的行，这些行在应用转置后成为 D 的列。

每个 CTA 一个 tile 是最简单可行的映射，但也很浪费。同一行中的每个 CTA 都会从 GMEM 重新加载同样的 A tile，同一列中的每个 CTA 都会重新加载同样的 B tile，因此没有复用相邻 CTA 已经拉入的数据。我们暂时保留这种浪费；persistent scheduling（{ref}`chap_gemm_async` 中的 Step 6）会回到这里，并让这些共享 operand 在 L2 中保持 hot。

**用你的 agent 试一试**：在 `M=N=K=256`、`BLK_M=BLK_N=128`、`BLK_K=64` 时，让它追踪 CTA `(1, 0)` 和 CTA `(0, 1)`。对每个 CTA，列出 `m_st`、`n_st`、每个 K iteration 加载的 A 和 B slice，以及写入的 D 区域。由于 kernel 计算的是 `D = A @ B.T`，哪些 B 行会成为 D 列？

### 完整 Kernel

这个 kernel 再次基于 Step 2，这次只有两个变化：grid shape 和 per-CTA offset。内部 K-loop 和 writeback 不变。imports 相同：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
```

grid 变成 `[M // BLK_M, N // BLK_N]`，而不是 `[1, 1]`；load 和 store 现在都按 CTA 自己的 `m_st` 和 `n_st` 加上 offset：

```python
def hgemm_v3(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        # 2D grid: one CTA per 128x128 output tile
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])
        wg_id = T.warpgroup_id([1])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
        pool.commit()

        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
            T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)

        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
        (128, 512), "float32", scope="tmem", allocated_addr=tmem_addr[0],
        layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

        phase_mma: T.int32 = 0

        # Per-CTA tile offsets
        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)

        # K-loop with offset A and B slices
        for i in T.serial(K_TILES):   # serial device loop (keeps the full-K A/B parameters correctly shaped)
            Tx.cta.copy(Asmem[:, :], A[m_st:m_st+BLK_M, i*BLK_K:(i+1)*BLK_K])
            Tx.cta.copy(Bsmem[:, :], B[n_st:n_st+BLK_N, i*BLK_K:(i+1)*BLK_K])

            T.cuda.cta_sync()

            if warp_id == 0:
                if T.ptx.elect_sync():
                    Tx.gemm_async(tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                                  accum=(i != 0), dispatch="tcgen05", cta_group=1)
                    T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)

            T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_mma ^= 1

        # Writeback to the correct output tile
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))

        Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
        T.ptx.tcgen05.wait.ld()

        Tx.cast(Dreg_f16[:], Dreg[:])
        m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
        Tx.copy(D[m_thr, n_st:n_st+BLK_N], Dreg_f16[:])

        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

## 练习

1. 在 Steps 1-3 中，`Tx.copy` 会在 MMA 之前把 A 和 B tile 移入 SMEM。为什么 kernel 需要在 `Tx.gemm_async` 读取这些 SMEM tile 之前调用 `T.cuda.cta_sync()`？
2. 在 Step 2 中，如果从 K-loop 中移除 `phase_mma ^= 1`，会发生什么？kernel 会等待每一次 MMA，还是后续某次 wait 可能过早通过？
3. 对 M=N=4096 且 BLK_M=BLK_N=128，Step 3 会启动多少个 CTA？哪些 operand tile 在逻辑上会被相邻 CTA 复用，而 Step 3 是否利用了这种复用？
