(chap_gemm_async)=
# 用 TMA 对 GEMM 做流水线化

:::{admonition} 概览
:class: overview

- basic GEMM 让 copy 一个 tile、计算、再 copy 下一个 tile 轮流进行，浪费了本可并行的时间。
- Step 4 切换到 TMA async loads，Step 5 对 SMEM 做 double-buffering 并 prefetch（PIPE_DEPTH=2）；完整的 load/compute overlap 会在 Step 7 通过 warp specialization 实现，Step 6 则用 tile scheduler 把 kernel 变成 persistent。
- 目标是在 Tensor Cores 处理当前 tile 的同时加载下一个 tile。
:::

Tensor Cores 是芯片上最昂贵的单元，而上一章得到的正确 tiled GEMM 会让它们在大部分时钟周期里闲置。Kernel 轮流工作：线程把一个 tile copy 到 shared memory，Tensor Cores 处理它，线程 copy 下一个 tile，Tensor Cores 等待。每个 stage 都阻塞在前一个 stage 上，尽管加载下一个 tile 和计算当前 tile 使用的是完全不同的硬件，本可以同时运行。缩小这个差距不需要新的数据路径；tile、layout 和数学已经正确。必须改变的是工作在 *什么时候* 发生，以及由 *谁* 调度。本章保持 tile 数据路径与之前完全相同，直接处理这种闲置。

我们通过三个增量步骤达到目标，开始之前先知道终点会很有帮助。在 Step 4 中，我们把大块 GMEM <-> SMEM transfer 交给 TMA，让专用 copy 硬件移动 tile，而不是让线程搬运。在 Step 5 中，我们加入两级 software pipeline，让下一个 K tile 在当前 tile 仍在相乘时有地方落下。在 Step 6 中，我们把 launch 改成由 tile scheduler 驱动的 persistent kernel，从而摊销 per-tile setup，并选择能保持 operand hot 的 tile 顺序。整个过程中，SMEM、TMEM 和 register layout 都保持上一章结束时的样子。唯一真正的新思想是硬件单元之间的异步交接：让一个 engine 跑在另一个前面，而不是让它们步调一致。

(chap_tma_async)=
## Step 4: TMA Async Load

第一步是把 copy 本身移出 critical path。回想 Steps 1-3 中 CTA 在做什么：每个线程都计算地址并发出 load 指令，只是为了把 tile 搬进 SMEM。这些 instruction bandwidth 被花在管道工作上，而不是数学上。Step 4 用 TMA 替换同步 `Tx.copy`：单个线程发出一个命令，TMA engine 自己完成整个 tile transfer。从这里开始，示例运行在完整的 M=N=K=4096 大小，而不是 Steps 1-3 的小规模；它们的端到端计时会出现在 {ref}`chap_gemm_advanced` 末尾的 *End-to-End Result* 表中。

> **本步骤改变的内容：Dispatch**
> - Scope：不变，一个 warpgroup。
> - Layout：不变，相同的 SMEM/TMEM/register tile。
> - Dispatch：GMEM → SMEM loads 从同步 `Tx.copy` 转移到 TMA engine。

### TMA 发起模式

Step 4 的唯一变化是用 TMA load 替换同步 tile copy，所以值得仔细看这个 load 是如何发起的。源代码中的改动只有几行，但这些行背后的执行模型完全不同。同步 `Tx.copy` 是 CTA 线程用自己的指令亲自完成的工作；TMA copy 是一个线程发出的命令，之后由 TMA 硬件负责所有移动。把二者并排看很有价值。

**之前（Step 3）**：全部 128 个线程参与 copy，随后 `cta_sync` 让 shared-memory 写入可见：
```python
Tx.cta.copy(Asmem[:, :], A[m_st:m_st+BLK_M, i*BLK_K:(i+1)*BLK_K])   # all 128 threads
Tx.cta.copy(Bsmem[:, :], B[n_st:n_st+BLK_N, i*BLK_K:(i+1)*BLK_K])
T.cuda.cta_sync()
```

**之后（Step 4）**：一个线程发起 TMA load，mbarrier 跟踪硬件 transfer 何时完成：
```python
tid = warp_id * 32 + lane_id                 # 0..127 within the warpgroup
if tid == 0:  # exactly one thread starts TMA
    Tx.copy_async(Asmem, A[...], dispatch="tma")
    Tx.copy_async(Bsmem, B[...], dispatch="tma")
    T.ptx.mbarrier.arrive.expect_tx(tma_bar, byte_count)  # bytes expected from TMA
T.ptx.mbarrier.try_wait(tma_bar, phase)                  # wait before MMA reads SMEM
```

注意，load 以 `tid == 0` 为 guard，而不是 `elect_sync()`，这一区别比看起来更重要。`elect.sync` 会在 *每个 warp* 中选出一个 active lane，而一个 warpgroup 有四个 warp，所以 `elect_sync()` 实际会让四个线程进入 load protocol。问题在于该 protocol 会向 mbarrier 宣告 expected byte count，而这个宣告必须恰好发生一次；四次宣告会破坏计数，wait 也不会正确释放。用 warpgroup-wide id 精确选出一个线程，是避免这种问题的干净做法。

我们也要诚实说明 speedup 来自哪里。Step 4 仍然在每次 TMA load 后等待，所以还没有把 load 和 compute 重叠起来；那是 Step 5 的工作。这里的收益纯粹来自数据移动路径的改变：

- `Tx.copy` 使用 CTA 线程计算地址并发出 load/store 指令。
- TMA 使用一条发出的命令启动硬件 tile transfer。地址生成、coalescing 和 swizzling 由 TMA descriptor 描述，并由 TMA engine 执行。

因此，即使 Step 4 仍然会阻塞每次 load，它仍会更快。TMA 吸收了 bulk transfer，让 CTA 线程不再花 instruction bandwidth 来搬运 tile，而仅凭这一点就足以改善性能。

### TMA Load 和 Store 同步

我们已经看到 TMA copy 如何发起；故事的另一半是知道它何时完成。切换到 TMA 同时改变两件事：谁启动 copy，以及代码如何知道 copy 结束。第一点在代码中很明显；第二点容易被忽略，弄错后得到的是静默的正确性 bug，而不是 crash。使用 `Tx.cta.copy` 时，CTA 线程共同完成 copy，后面的 `cta_sync()` 足以知道它已完成。使用 TMA 时，一个被选中的线程发出 `Tx.copy_async(..., dispatch="tma")`，engine 按自己的调度执行 transfer，并通过 mbarrier 发出完成信号。

这正是 `cta_sync()` 不再足够的原因。`cta_sync()` 只等待 CTA 自己的线程，并且只排序它们的 shared-memory 写入；它完全不知道正在飞行的 TMA transfer，所以即使 tile 还在到达，它也会直接返回。修复方法是显式表示完成：对于 TMA load，被选中的线程先告诉 mbarrier 需要等待多少字节，然后 CTA 在任何 MMA 触碰 SMEM tile 之前等待 *那个* mbarrier。下图从头到尾追踪这个 handshake。

![TMA Async Load：同步流程](../img/tma_sync_flow.png)

上图隔离了 load-side handshake：一个被选中的线程启动 TMA，mbarrier 统计 expected bytes，MMA 在读取 SMEM 前等待释放。图中写着 "Elected Thread" 的地方，指的是启动 TMA 的 selected thread，在我们的代码里就是 `tid == 0` 线程，而不是 `elect_sync()` lane。

把 load 路径合起来看：selected thread 发出两个 `copy_async` 调用，并接着调用 `arrive.expect_tx(total_bytes)`，其中 byte count 精确说明 mbarrier 应该等多少数据。一旦 engine 移动完这么多字节，匹配的 `mbarrier.try_wait(phase)` 就会释放，只有此时 SMEM tile 才能安全送入 MMA。

store 侧走的是同样的硬件，但等待方式不同，所以最好在脑中把两套 protocol 分清：load 用 mbarrier 和 byte count 跟踪完成；store 用 commit groups 和 wait groups 跟踪完成。线程把 fp16 结果写入 `Dsmem` 并同步后，一个 selected thread 启动 `Tx.copy_async(D[...], Dsmem, dispatch="tma")`，随后 `cp_async.bulk.commit_group()` 加 `cp_async.bulk.wait_group(0)` 会阻塞，直到 store 排空。这个 wait 不是可选项：在上一次 store 离开前，`Dsmem` 不能被下一个 tile 复用。

**用你的 agent 试一试**：追踪 Step 4 中一个 K tile 的 load 和 store 同步。识别哪个线程启动每个 TMA 命令，哪个 mbarrier 或 commit group 跟踪完成，哪个 wait 保护 MMA 对 `Asmem` 和 `Bsmem` 的读取，哪个 wait 保护 `Dsmem` 的复用。为什么这里用 `elect_sync()` 选择 TMA load protocol 的线程是错的？

### 完整 Kernel

完整 kernel 把 TMA load 和 store 合入 Step 3 结构，其余结构保持不变。imports 与之前相同：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
```

它包在 `hgemm_v4(M, N, K)` 中，这是我们后面一直沿用的模式：wrapper 把 shape-dependent constants 和 layout 放在使用它们的 kernel 旁边。

```python
def hgemm_v4(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K
    F16_SIZE = 2

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_N))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])
        wg_id = T.warpgroup_id([1])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])
    
        # --- SMEM allocation (now includes Dsmem for TMA store) ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma_bar = pool.alloc((1,), "uint64", align=8)
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout)
        pool.commit()
    
        # --- Barrier + TMEM init ---
        if warp_id == 0 and lane_id == 0:
            T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
            T.ptx.mbarrier.init(tma_bar.ptr_to([0]), 1)
        if warp_id == 0:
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
        phase_tma: T.int32 = 0
        phase_mma: T.int32 = 0
    
        # --- Inline helpers ---
        @T.inline
        def tma_load(k_st):
            tma_config = T.meta_var({
                "dispatch": "tma", "cta_group": 1,
                "mbar": tma_bar.ptr_to([0])
            })
            Tx.copy_async(Asmem[:, :],
                          A[m_st : m_st + BLK_M, k_st : k_st + BLK_K],
                          **tma_config)
            Tx.copy_async(Bsmem[:, :],
                          B[n_st : n_st + BLK_N, k_st : k_st + BLK_K],
                          **tma_config)
            T.ptx.mbarrier.arrive.expect_tx(
                tma_bar.ptr_to([0]),
                (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE
            )
    
        @T.inline
        def mma(accum):
            Tx.gemm_async(
                tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                accum=accum, dispatch="tcgen05", cta_group=1
            )
            T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)
    
        # --- K-loop with TMA async ---
        tid = T.meta_var(warp_id * 32 + lane_id)
        for k in range(K_TILES):
            k_st = T.meta_var(k * BLK_K)
    
            # Single thread issues TMA load
            if tid == 0:
                tma_load(k_st)
    
            # Wait for TMA to finish; the mbarrier release carries SMEM
            # visibility to the subsequent MMA, so no extra fence is needed.
            T.ptx.mbarrier.try_wait(tma_bar.ptr_to([0]), phase_tma)
    
            # Single thread issues MMA
            if tid == 0:
                mma(accum=k != 0)
    
            # Wait for MMA to finish
            T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_tma ^= 1
            phase_mma ^= 1
    
        # --- TMA Store Writeback ---
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
    
        # Read TMEM -> registers (async; wait.ld then cta_sync to ensure read completes)
        Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
        T.ptx.tcgen05.wait.ld()
        T.cuda.cta_sync()
        # Cast fp32 -> fp16
        Tx.cast(Dreg_f16[:], Dreg[:])
        # Write registers -> Dsmem, flush, then sync
        Tx.copy(Dsmem[warp_id * 32 + lane_id, 0:BLK_N], Dreg_f16[:])
        T.ptx.fence.proxy_async("shared::cta")
        T.cuda.warpgroup_sync(10)
        # TMA store: Dsmem -> GMEM. One selected thread starts the store and drains the
        # store group before Dsmem is reused.
        if tid == 0:
            Tx.copy_async(D[m_st : m_st + BLK_M, n_st : n_st + BLK_N],
                          Dsmem[:, :], dispatch="tma")
            T.ptx.cp_async.bulk.commit_group()
            T.ptx.cp_async.bulk.wait_group(0)
        T.cuda.warpgroup_sync(10)
    
        # --- Deallocate TMEM ---
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

### Kernel 中的 TMA 配置

这个 kernel 的大部分内容都继承自 Step 3。真正承载 TMA 语义的只有五个配置点，值得逐一认清：

- **TMA config**：`{"dispatch": "tma", "cta_group": 1, "mbar": tma_bar.ptr_to([0])}` 告诉 `Tx.copy_async` 使用 TMA，并通过 `tma_bar` 报告 load 完成。

- **Byte count**：`(BLK_M * BLK_K + BLK_N * BLK_K) * 2` 是两个 fp16 operand tile 加载的字节数。`arrive.expect_tx(...)` 将这个计数交给 mbarrier。

- **mbarrier initialization**：`init(tma_bar.ptr_to([0]), 1)` 创建 TMA load 使用的 completion barrier。

- **`@T.inline`**：`tma_load(...)` 和 `mma(...)` 是 helper function。它们会在 compile time 展开到 kernel body 中，并且可以使用外层 kernel 的变量。

- **TMA store synchronization**：epilogue 先把 fp16 行写入 `Dsmem`。`fence.proxy_async` 和 `warpgroup_sync` 让这些线程写入的 SMEM 值对 TMA store 路径就绪。随后 store 使用 `commit_group()` 和 `wait_group(0)` 等待 SMEM-to-GMEM transfer 完成。

到这里我们有了正确的部件，但节奏仍然不对。Step 4 仍然先完成每个 load，再启动对应 MMA，所以 load 和 multiply 实际上从未同时运行；我们费力拆开的两个 engine 仍在轮流工作。下一步保持 TMA load 和 store 路径不变，只重新安排 schedule，让加载一个 K tile 可以在另一个 tile 的 compute 进行时发生。

(chap_software_pipeline)=
## Step 5: Software Pipeline（PIPE_DEPTH=2）

既然两个 engine 明显独立，为什么 Step 4 不能把 load 与 compute 重叠？障碍其实是 storage。只有一对 SMEM tile 时，下一个 load 无处可去：它不能在当前 MMA 完成读取这对 tile 之前开始，因为过早开始会覆写仍在使用的数据。Step 5 通过对 shared memory 做 double-buffering 来消除这个 storage conflict。单 warpgroup loop 仍然会在发起下一个 TMA load 前等待每次 MMA，但它现在有了不同的 stage 可用于 prefetch 和复用。我们仍然使用完整的 M=N=K=4096 大小。

> **本步骤改变的内容：Layout**
> - Scope：不变，一个 warpgroup。
> - Layout：单个 SMEM tile pair 变成一个 `PIPE_DEPTH`-stage ring buffer。
> - Dispatch：不变，TMA load 和 `tcgen05` MMA；本步骤加入 prefetch 和 stage 复用，完整 load/compute overlap 会在 Step 7 到来。

### Pipeline 走查

当 `PIPE_DEPTH=2` 时，kernel 分配两个 SMEM stage，让 load 路径和 MMA 路径拥有不同 slot。

请把下图读作两级 buffer 想要启用的 pipeline 结构，而不是这个单 warpgroup kernel 的精确执行轨迹。Step 5 构建 ring buffer 并 prefetch 后续 stage，但 main loop 仍然在发出下一个 TMA load 前等待当前 MMA。完整的 load/compute overlap 会在 Step 7 到来，届时 warp specialization 会把 TMA 和 MMA 分成不同角色。

![*PIPE_DEPTH=2 的 Pipeline：目标 schedule；这个单 warpgroup step 只做 prefetch，完整 overlap 会在 Step 7 随 warp specialization 到来*](../img/pipe_depth2.png)

primed 之后，loop 会在两个 stage 之间交替。两个 TMA load 先填满两个 stage；之后 loop 等待当前 stage，基于它运行 MMA，等待该 MMA 完成读取该 stage，再把 `k + PIPE_DEPTH` 的 load 启动到刚刚可复用的 stage 中。这还不是并发的 TMA/MMA schedule，但它建立了 Step 7 会拆分给 producer 和 consumer 角色的 ring-buffer 结构。

具体来说，代码相对 Step 4 有四处差异：

1. `Asmem` 和 `Bsmem` 增加前导 `PIPE_DEPTH` 维度，所以每个 stage 都有自己的 SMEM storage。
2. `tma_bar` 变成数组，每个 stage 一个 mbarrier。
3. main K loop 之前，kernel prefetch 前两个 stage。
4. K loop 使用 `stage = k % PIPE_DEPTH`：等待当前 stage，在它上面运行 MMA，然后为 `k + PIPE_DEPTH` 复用该 stage。

### Pipeline 机制

**1. Prefetch**：main loop 运行前，先加载前 `PIPE_DEPTH` 个 stage，这样 loop 第一次迭代就总能找到已经等待它的数据：
```python
for s in range(min(PIPE_DEPTH, K_TILES)):
    tma_load(s, s * BLK_K)
```

**2. Main loop**：对每个 K tile，等待其 stage 就绪，在它上面运行 MMA，然后立刻让这个已释放的 stage 重新工作，发起超前 `PIPE_DEPTH` 的 tile load：
```python
stage = k % PIPE_DEPTH
wait(tma_bar[stage], phase_tma)
mma(stage, accum)
wait(mma_bar[0], phase_mma)
phase_mma ^= 1
tma_load(stage, next_k * BLK_K)
```

**3. Phase management**：这是容易绊倒人的部分，但规则其实比第一眼看起来简单。每个 barrier 的 phase 翻转规则直接来自该 barrier 有多少 slot，这也是两个 barrier 翻转节奏不同的原因。MMA accumulator 位于一个 TMEM slot 中，所以 `mma_bar` 是单个 barrier（`mma_bar.ptr_to([0])`），每个 iteration 都会重新访问；每个 iteration 都重新访问的 barrier，phase 必须每个 iteration 翻转。TMA barrier 是另一个故事：它们构成一个 `PIPE_DEPTH` 元素数组，每个 stage 一个 barrier，而任意 stage 的 barrier 只有在 ring 走完一圈后才会再次遇到。因此 `phase_tma` 只在 stage index 回绕到 0 时翻转：
```python
if stage == PIPE_DEPTH - 1:
    phase_tma ^= 1
```

**用你的 agent 试一试**：在 `PIPE_DEPTH=2` 且 `K_TILES=5` 时，让它追踪 main loop。对每个 `k`，列出 `stage`、传给 waits 的 `phase_tma` 和 `phase_mma`，以及是否发出新的 prefetch。`phase_tma` 究竟在哪里翻转，为什么最后两个 iteration 没有 prefetch？

### 完整 Kernel

完整 kernel 保持 Step 4 的 TMA load 和 store 路径不变，然后用 staged buffer 和刚刚描述的 phase logic 包起来。imports 不变：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
```

它包在 `hgemm_v5(M, N, K)` 中。`PIPE_DEPTH=2` 常量设置 pipeline stage 的数量（这里是两个，也就是 double buffering）：

```python
PIPE_DEPTH = 2

def hgemm_v5(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")
    F16_SIZE = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    # Double-buffered layouts: first dimension is pipeline stage
    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (BLK_M, BLK_N))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])
        wg_id = T.warpgroup_id([1])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        # --- SMEM allocation ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        # Double-buffered TMA barriers (one per stage), single MMA barrier
        tma_bar = pool.alloc((PIPE_DEPTH,), "uint64", align=8)
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout)
        pool.commit()

        # Initialize barriers: PIPE_DEPTH for TMA, 1 for MMA
        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
                for s in range(PIPE_DEPTH):
                    T.ptx.mbarrier.init(tma_bar.ptr_to([s]), 1)
        if warp_id == 0:
            T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)

        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
            (128, 512), acc_type, scope="tmem", allocated_addr=tmem_addr[0],
            layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)])
        )

        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)
        phase_tma: T.int32 = 0
        phase_mma: T.int32 = 0

        @T.inline
        def tma_load(stage, k_offset):
            tma_config = T.meta_var({
                "dispatch": "tma", "cta_group": 1,
                "mbar": tma_bar.ptr_to([stage])
            })
            Tx.copy_async(Asmem[stage, :, :],
                          A[m_st:m_st+BLK_M, k_offset:k_offset+BLK_K],
                          **tma_config)
            Tx.copy_async(Bsmem[stage, :, :],
                          B[n_st:n_st+BLK_N, k_offset:k_offset+BLK_K],
                          **tma_config)
            T.ptx.mbarrier.arrive.expect_tx(
                tma_bar.ptr_to([stage]),
                (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)

        @T.inline
        def mma(stage, accum):
            Tx.gemm_async(tmem[:, :BLK_N], Asmem[stage, :, :], Bsmem[stage, :, :],
                          accum=accum, dispatch="tcgen05", cta_group=1)
            T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)

        tid = T.meta_var(warp_id * 32 + lane_id)

        # === Prefetch: load first PIPE_DEPTH stages ===
        if tid == 0:
            for s in range(min(PIPE_DEPTH, K_TILES)):
                tma_load(s, s * BLK_K)

        # === Main loop ===
        for k in range(K_TILES):
            stage = k % PIPE_DEPTH

            # Wait for TMA to finish loading this stage
            T.ptx.mbarrier.try_wait(tma_bar.ptr_to([stage]), phase_tma)

            # MMA on this stage's data
            if tid == 0:
                mma(stage, accum=(k != 0))

            T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_mma ^= 1

            # Issue next prefetch load (k + PIPE_DEPTH)
            next_k = k + PIPE_DEPTH
            if next_k < K_TILES:
                if tid == 0:
                    tma_load(stage, next_k * BLK_K)

            # TMA phase flips when stage wraps around
            if stage == PIPE_DEPTH - 1:
                phase_tma ^= 1

        # === TMA Store Writeback: TMEM -> RF -> Dsmem -> TMA -> GMEM ===
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
        Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
        T.ptx.tcgen05.wait.ld()
        T.cuda.cta_sync()
        Tx.cast(Dreg_f16[:], Dreg[:])
        Tx.copy(Dsmem[warp_id * 32 + lane_id, 0:BLK_N], Dreg_f16[:])
        T.ptx.fence.proxy_async("shared::cta")
        T.cuda.warpgroup_sync(10)
        if tid == 0:
            Tx.copy_async(D[m_st : m_st + BLK_M, n_st : n_st + BLK_N],
                          Dsmem[:, :], dispatch="tma")
            T.ptx.cp_async.bulk.commit_group()
            T.ptx.cp_async.bulk.wait_group(0)
        T.cuda.warpgroup_sync(10)

        # Deallocate TMEM
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

(chap_persistent_kernel)=
## Step 6: Persistent Kernel + Tile Scheduler

到目前为止，所有优化都发生在单个 tile 内部。Step 6 改变问题的尺度，在 tile 之间做优化。

Step 5 每个 128 x 128 输出 tile 启动一个 CTA。对于 4096 x 4096 输出，这意味着 1024 个独立 CTA，每个 CTA 都要付出自己的 setup cost，然后在 tile 完成的瞬间消失。

Step 6 改为启动固定 CTA 池，再让每个 CTA 依次处理多个 tile。这带来两个收益：setup work 被摊销到多个 tile 上；tile assignment 移到 kernel 内部，scheduler 可以选择复用 operand 的顺序。我们仍然保持完整 M=N=K=4096 大小。

> **本步骤改变的内容：Scope**
> - Scope：固定池中的 persistent CTA，每个 CTA 通过 scheduler loop 处理多个输出 tile。
> - Layout：不变，仍是相同的 per-tile SMEM/TMEM/register 路径。
> - Dispatch：不变。

### Persistent 调度

persistent kernel 的定义性思想是：它按硬件规模而不是问题规模设置 grid。无论输出 tile 有多少，它都会启动 `SM_COUNT` 个 CTA，大致每个 SM 一个，目标是让每个 SM 持续忙碌。我们刻意说“大致”，因为精确 1:1 residency 并不保证；它取决于 occupancy，也取决于硬件如何调度 CTA。

在这里目标的 B200 上，`SM_COUNT=148`。这 148 个 CTA 中的每个，都会 loop 处理 `ClusterPersistentScheduler2D` 分配给它的 tile。

第一个收益是摊销。TMEM allocation、barrier initialization 和 scheduler state 现在每个 CTA 只发生一次，并复用于该 CTA 处理的大约 7 个 tile，而不是在 1024 个一次性 CTA 上重复。

第二个收益来自 scheduler 选择的顺序。设置 `l2_group_size=8` 会把邻近 tile 组合起来，所以共享同一 row band 的 tile 会复用相同的 A row-tile，共享同一 column band 的 tile 会复用相同的 B tile。连续运行这些 tile，可以让 operand 在 L2 中保持 hot，而不是从 HBM 重新获取。这正是 Step 3 没有利用的复用。

```python
bx = T.cta_id([SM_COUNT])  # 1D grid, one CTA per SM

tile_scheduler = ClusterPersistentScheduler2D(
    "ts",
    num_m_tiles=M // BLK_M,
    num_n_tiles=N // BLK_N,
    l2_group_size=8,       # Group 8 nearby tiles together
    num_clusters=SM_COUNT
)
tile_scheduler.init(bx)
```

loop 处理多个 tile 会带来一个容易错过的正确性后果。每个 tile 都运行自己全新的 K-loop，这意味着它的 barrier phase 必须从已知状态开始。Step 5 中一个 CTA 只处理一个 tile，所以只初始化一次 `phase_tma` 和 `phase_mma` 完全没问题。Step 6 中这些 initializer 必须移到 `while tile_scheduler.valid()` loop *内部*，这样每个 tile 开始时的 phase state 才与它自己的 TMA 和 MMA 工作匹配，而不是继承上一个 tile 偶然留下的状态：

```python
while tile_scheduler.valid():
    phase_tma: T.int32 = 0
    phase_mma: T.int32 = 0
    ...
```

### 完整 Kernel

从结构上看，这个 kernel 只是把 Step 5 的 pipeline 包在 tile-level outer loop 中。唯一的新依赖是 scheduler 本身，我们和其他内容一起 import：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
from tvm.tirx.lang.tile_scheduler import ClusterPersistentScheduler2D
```

grid dimension 现在只是 `SM_COUNT`，而不是 `(M//BLK_M, N//BLK_N)`，`ClusterPersistentScheduler2D` 接管把 tile 分配给每个 CTA 的工作：

```python
SM_COUNT = 148  # Number of SMs on NVIDIA B200 GPU
PIPE_DEPTH = 2

def hgemm_v6(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")
    F16_SIZE = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (BLK_M, BLK_N))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        # 1D grid: one CTA per SM (not a 2D grid anymore!)
        bx = T.cta_id([SM_COUNT])
        wg_id = T.warpgroup_id([1])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        # --- SMEM allocation (same as Step 5) ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma_bar = pool.alloc((PIPE_DEPTH,), "uint64", align=8)
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout)
        pool.commit()

        # --- Barrier + TMEM init (same as Step 5) ---
        if warp_id == 0 and lane_id == 0:
            T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
            for s in range(PIPE_DEPTH):
                T.ptx.mbarrier.init(tma_bar.ptr_to([s]), 1)
        if warp_id == 0:
            T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)
        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
            (128, 512), acc_type, scope="tmem", allocated_addr=tmem_addr[0],
            layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)])
        )

        # Tile scheduler: assigns tiles to CTAs in L2-friendly order
        tile_scheduler = ClusterPersistentScheduler2D(
            "ts",
            num_m_tiles=M // BLK_M,
            num_n_tiles=N // BLK_N,
            l2_group_size=8,
            num_clusters=SM_COUNT
        )
        tile_scheduler.init(bx)

        tid = T.meta_var(warp_id * 32 + lane_id)

        @T.inline
        def tma_load(stage, k_offset, m_st, n_st):
            tma_config = T.meta_var({
                "dispatch": "tma", "cta_group": 1,
                "mbar": tma_bar.ptr_to([stage])
            })
            Tx.copy_async(Asmem[stage, :, :],
                          A[m_st:m_st+BLK_M, k_offset:k_offset+BLK_K],
                          **tma_config)
            Tx.copy_async(Bsmem[stage, :, :],
                          B[n_st:n_st+BLK_N, k_offset:k_offset+BLK_K],
                          **tma_config)
            T.ptx.mbarrier.arrive.expect_tx(
                tma_bar.ptr_to([stage]),
                (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)

        @T.inline
        def mma(stage, accum):
            Tx.gemm_async(tmem[:, :BLK_N], Asmem[stage, :, :], Bsmem[stage, :, :],
                          accum=accum, dispatch="tcgen05", cta_group=1)
            T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)

        # === Outer loop: iterate over tiles ===
        while tile_scheduler.valid():
            # Get current tile position from scheduler
            m_st = T.meta_var(tile_scheduler.m_idx * BLK_M)
            n_st = T.meta_var(tile_scheduler.n_idx * BLK_N)

            # === Inner loop: same pipeline as Step 5 ===
            phase_tma: T.int32 = 0
            phase_mma: T.int32 = 0

            # Prefetch first PIPE_DEPTH stages
            if tid == 0:
                for s in range(min(PIPE_DEPTH, K_TILES)):
                    tma_load(s, s * BLK_K, m_st, n_st)

            # Main K-loop
            for k in range(K_TILES):
                stage = k % PIPE_DEPTH
                T.ptx.mbarrier.try_wait(tma_bar.ptr_to([stage]), phase_tma)
                if tid == 0:
                    mma(stage, accum=(k != 0))
                T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
                phase_mma ^= 1
                next_k = k + PIPE_DEPTH
                if next_k < K_TILES:
                    if tid == 0:
                        tma_load(stage, next_k * BLK_K, m_st, n_st)
                if stage == PIPE_DEPTH - 1:
                    phase_tma ^= 1

            # === TMA Store Writeback: TMEM -> RF -> Dsmem -> TMA -> GMEM ===
            Dreg = T.alloc_local((BLK_N,), acc_type)
            Dreg_f16 = T.alloc_local((BLK_N,), d_type)
            Dreg_wg = Dreg.view(128, BLK_N,
                                layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
            Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
            T.ptx.tcgen05.wait.ld()
            T.cuda.cta_sync()
            Tx.cast(Dreg_f16[:], Dreg[:])
            Tx.copy(Dsmem[warp_id * 32 + lane_id, 0:BLK_N], Dreg_f16[:])
            T.ptx.fence.proxy_async("shared::cta")
            T.cuda.warpgroup_sync(10)
            if tid == 0:
                Tx.copy_async(D[m_st : m_st + BLK_M, n_st : n_st + BLK_N],
                              Dsmem[:, :], dispatch="tma")
                T.ptx.cp_async.bulk.commit_group()
                T.ptx.cp_async.bulk.wait_group(0)
            T.cuda.warpgroup_sync(10)

            T.cuda.cta_sync()
            tile_scheduler.next_tile()  # Move to next tile

        # Deallocate TMEM
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

## 练习

1. 在 Step 4 中，`arrive.expect_tx` 使用 `(BLK_M * BLK_K + BLK_N * BLK_K) * 2` 字节。如果这个 byte count 太小或太大，mbarrier 会等待什么？
2. 在 Step 5 中，为什么每个 SMEM stage 都需要自己的 TMA barrier，而不是两个 stage 共用一个 `tma_bar`？
3. 在 Step 6 中，`BLK_M=BLK_N=128` 的 4096 x 4096 输出包含多少个输出 tile？在 `SM_COUNT=148` 时，每个 persistent CTA 平均处理多少个 tile？
