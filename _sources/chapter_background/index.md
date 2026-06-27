(chap_background)=
# GPU 执行模型

:::{admonition} 概览
:class: overview

- 一个 kernel 会在不同内存空间（寄存器、SMEM、GMEM、TMEM）之上，跨线程层次结构（thread → warp → warpgroup → CTA → cluster → grid）运行。
- 计算分为 CUDA cores 和 Tensor Cores；TMA 等专用引擎负责移动供它们使用的数据。
- 一个 kernel 是一条流水线：它把数据在这些内存空间之间分阶段移动，并在独立的计算引擎和数据移动引擎之间交接工作；反复出现的目标是让这些引擎同时保持忙碌。
:::

要编写快速的 GPU 程序，理解硬件本身以及代码如何在硬件上运行非常重要。本章概览 GPU 执行模型：执行工作的线程层次结构，保存和移动数据的内存空间，以及承担主要工作的计算和数据移动引擎。我们会先逐一介绍这些组成部分，然后把它们放进一条 GEMM 流水线中，说明数据和执行如何在硬件中流动。书中后续几乎每一种优化，都是以某种方式在这些相同组成部分之间安排工作。

现代 GPU 还包含许多专用硬件单元。作为第一印象，下面的交互式 demo 展示了 Blackwell streaming multiprocessor 内部的主要元素，然后我们再逐一放大每个部分。你可以点击每个部分查看细节。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/sm_architecture.html" title="Blackwell SM architecture" loading="lazy"
        style="width:100%; min-width:1320px; height:680px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：Blackwell SM，展示它的 warps/warpgroups、shared memory、Tensor Memory，以及 Tensor Core 和 TMA 引擎。*

## 执行层次结构

我们从执行工作的线程开始。GPU 并不会把数千个线程呈现为一个扁平池。相反，它把线程组织成嵌套层次结构，因为协作会同时发生在几个不同尺度上。每一层的存在，都是为了让某个尺度上的协作变得便宜。下图展示了 Blackwell 上的层次结构；你可以点击每一层来高亮它。

```{raw} html
<iframe src="../demo/thread_hierarchy.html" title="Blackwell thread hierarchy" loading="lazy"
        style="width:100%; min-width:900px; height:520px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：点击某一层：thread → warp → warpgroup → CTA → cluster → grid。*

- **Thread**：标量执行单元。每个 thread 都有自己的程序计数器和寄存器，并由其 warp 内的 lane ID 标识。
- **Warp**：以 SIMT（*single instruction, multiple threads*）方式执行的 32 个 thread。一个 warp 的各个 lane 会一起发出同一条指令，但每个 lane 保留自己的寄存器，也可以单独被 mask 掉，这使得同一 warp 的不同 lane 能够沿不同分支执行。
- **Warpgroup**：四个连续 warp，即 128 个 thread。Hopper 引入 warpgroup，作为发出 warpgroup 级 MMA (`wgmma`) 的单位；在 Blackwell 上，它承担第二个角色：Tensor Memory 访问的协作单位，128 个 thread 一起把一个 TMEM tile 移入或移出寄存器。
- **CTA**（*Cooperative Thread Array*，CUDA 也称为 thread block）：硬件调度的基本单位。一个 CTA 在单个 SM 上运行，并拥有该 SM 内一块私有 shared-memory 分配。多个 CTA 可以同时驻留在同一个 SM 上；当它们同时驻留时，会瓜分该 SM 的 shared-memory 容量。
- **Cluster**：一组相互协作的 CTA，它们可以位于不同 SM 上。cluster 中的 CTA 可以相互同步，并能读写彼此的 shared memory，这种能力称为 distributed shared memory。

这些层级值得仔细理解，因为与早期架构不同，Blackwell 的关键操作**并不全都由同一组线程发出**。TMA copy 由单个 thread 启动，然后由硬件执行。TMEM 到寄存器的 load 是 warpgroup-distributed：四个 warp 协作，每个 warp 移动 TMEM tile 中自己的切片。一个 `tcgen05` MMA 由一个被选出的 thread 提交，而 clustered MMA 会同时跨两个 CTA。因此，每种操作都有自己的自然粒度，执行它的线程集合就是我们所说的操作 **scope**，也就是本书反复回到的三个设计要素（scope、layout 和 dispatch）中的第一个。

## 内存空间

这个层次结构中的 thread 速度取决于数据能否及时到达它们，因此接下来要看数据位于何处。不存在一种既大又快的单一内存；物理规律迫使容量和速度之间做取舍。因此 GPU 提供的不是一种内存，而是多种内存，每一种都在不同位置折中，而 kernel 的工作就是让数据在它们之间移动。每个空间都有自己的容量、延迟，以及谁可以访问它的规则。

| 内存 | 所有权 | 角色 | 说明 |
|--------|-----------|------|-------|
| **Global (GMEM)** | 设备范围 | 持久张量存储 | 大容量 HBM，由所有 SM 共享 |
| **Shared (SMEM)** | 每个 CTA（一个 SM） | Tile staging | 低延迟 scratchpad；B200 上最高 228 KB/SM |
| **Tensor Memory (TMEM)** | 每个 CTA | MMA accumulator 存储 | Blackwell 新增；由 `tcgen05` 使用 |
| **Register File (RF)** | 每个 thread | 标量和每线程 tile fragment | 快速；保存 epilogue/临时值 |

按顺序读，这些空间描述了一条路径。本书中几乎每个 kernel 的数据路径都是 **GMEM → SMEM →（compute）→ registers → SMEM → GMEM**；对于 tensor-core kernel，TMEM 位于这条路径的中间，在数学计算运行时保存 accumulator。

在这四者中，**Tensor Memory (TMEM)** 是唯一在 Blackwell 之前硬件中没有对应物的内存，它的完整细节会留到 {ref}`chap_tensor_cores`。不过现在理解它的动机很有价值。早期 GPU 把大型 MMA accumulator 保存在寄存器中，与其他用途竞争这一稀缺资源。Blackwell 则把 `tcgen05` accumulator 输出写入 TMEM，这是一个 CTA 范围的 2D scratchpad，每个 CTA 有 128 个 lane，最多 512 个 32-bit column（该数组物理上位于 SM 上）。随后 kernel 必须在 epilogue 之前显式地把 TMEM 读回寄存器。这个额外步骤并非免费，它带来的两个后果会在全书反复出现。第一，TMEM read 是**显式且 warpgroup-distributed** 的，由一个 warpgroup 的四个 warp 协作完成。第二，TMEM 与寄存器不同，必须**显式分配和释放**。

### 跨 Cluster 的 Distributed Shared Memory

cluster 是层次结构中唯一其成员可以跨多个 SM 的层级，而这种范围带来了其他层级没有的内存能力。一个 CTA 在一个 SM 上运行，并使用该 SM 的 shared memory，但单个 CTA 的 SMEM 预算有限，大 tile 往往需要比一个 block 单独能提供的更多 operand 存储或更多重用。Hopper 的答案是 **thread block cluster**：一组比独立 block 协作得更紧密的 CTA，它们可以一起同步，并读写彼此的 shared memory，这种能力称为 **distributed shared memory (DSMEM)**。Blackwell 保留了 cluster，并通过动态调度（{ref}`chap_clc`）和 2-CTA cooperative MMA 对其进行了扩展。

DSMEM 允许一个 CTA 直接寻址和访问 peer CTA 的 shared memory。一个 thread 可以指定 peer 的 SMEM 中的位置，并把一个 tile 从自己的 SMEM 批量复制到 peer 的 SMEM；一旦字节落地，就提升 completion barrier（{ref}`chap_async_barriers`）。第三部分的 2-CTA cluster GEMM 正是建立在这个机制之上，用它在一对 CTA 之间共享 operand tile，而完全不需要把数据绕回 global memory。

下图展示了 CTA cluster 使额外的 DSMEM hop 成为可能；点击某个部分可以看到每个 CTA 拥有什么，以及跨 CTA read 在哪里发生。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/cta_cluster.html" title="A 2-CTA cluster sharing distributed shared memory" loading="lazy"
        style="width:100%; min-width:720px; height:580px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：一个 2-CTA cluster，其中每个 CTA 拥有 A 的一半和 B 的一半，跨 cluster（DSMEM）读取对方的 B，这一对 CTA 共同产生一个 256×256 输出 tile。*

## 计算：CUDA Cores 和 Tensor Cores

thread 和它们移动的数据最终必须在算术单元相遇，而一个 SM 提供的是两类不同的数学引擎，而不是单一引擎。两者之间的分工塑造了几乎每个 kernel 的写法，并且它们扮演互补角色。

- **CUDA cores** 是通用 SIMT ALU。它们运行标量和向量指令，处理索引算术、elementwise math、reduction 和控制流，也就是围绕重型矩阵工作的 glue logic。
- **Tensor Cores** 是固定功能单元，以 *tile* 粒度执行密集矩阵 multiply-accumulate，在一条指令中计算 $D = AB + C$。

这种划分很重要，因为 Tensor Cores 提供的算术吞吐远高于 CUDA cores，FLOP/s 通常高一个数量级或更多，因此密集线性代数（GEMM、convolution 和 attention）只有在 Tensor Cores 上运行时才能达到峰值性能。因此，获得性能很大程度上就是让这些 Tensor Cores 不断有数据可算。随 GPU 代际变化的是 Tensor Cores *如何* 被编程，以及它们的结果 *落在哪里*。Hopper 引入了异步 warpgroup MMA (`wgmma.mma_async`)；Blackwell 的第五代 Tensor Core `tcgen05` 则把 accumulator 放入 Tensor Memory 而不是寄存器，我们会在 {ref}`chap_tensor_cores` 专门讨论它。

cluster 以两种方式扩展这些引擎，这两种方式会在 GEMM 章节中反复出现。**2-CTA cooperative MMA** 允许两个 CTA 各自贡献自己的 SMEM operand，合成一个更大的 Tensor Core MMA tile。**TMA multicast** 允许数据移动引擎的一次 load 把同一个 GMEM tile 发送给多个 CTA，从而消除多个独立 load 原本会产生的冗余 global traffic。两者都建立在前面介绍的 distributed shared memory 之上。

## GEMM 数据流水线

到目前为止，我们已经分别介绍了各个硬件单元。为了看到它们如何协同工作，可以用一条典型的通用矩阵乘法（GEMM）流水线作为例子。下面的交互式 demo 展示了三阶段 GEMM tile 流水线中涉及的单元；点击 `tma load` 等动作，可以高亮它在硬件单元之间经过的数据路径。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/pipeline_arch.html" title="Blackwell GEMM data pipeline" loading="lazy"
        style="width:100%; min-width:1320px; height:680px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：Blackwell 上的 load → MMA → epilogue 流水线；点击某个动作可追踪它穿过硬件单元的数据路径。*

一个 GEMM tile 会流经三个阶段。

1. **Load。** TMA copy（{ref}`chap_tma`）把 A 或 B operand tile 从 GMEM 流式搬到 SMEM。一个 thread 发出 copy，并预先记录预计到达的字节数。随着字节落地，TMA 引擎报告进度，只有当所有预期字节都交付后，completion barrier 才会翻转。
2. **Compute。** `tcgen05` MMA（{ref}`chap_tensor_cores`）从 SMEM 读取 operand tile，并把乘积累加到 TMEM tile。一个被选出的 thread 发出它，并在数学计算完成时 signal 一个 barrier。
3. **Epilogue。** warpgroup 把 TMEM accumulator 读回寄存器，将结果转换为输出 dtype，并把它存到 GMEM，常见做法是先经由 SMEM staging，然后发出 TMA store。

这样写出来，三个阶段看起来严格顺序执行，但慢 kernel 和快 kernel 之间的全部差别都在于 **overlap**。朴素 kernel 确实按顺序运行这些步骤（load、wait、compute、wait、store），因此每个引擎都会在等待前一个引擎时空闲。快速 kernel 则对它们做流水化：当 Tensor Core 正在 tile `k` 上计算时，TMA 引擎已经在获取 tile `k+1`，epilogue 正在排空 tile `k-1`，所以三个引擎同时保持忙碌。让三个异步引擎安全地把工作交给彼此，正是 barrier 和 phase 模型（{ref}`chap_async_barriers`）的任务，第三部分的 GEMM 阶梯就是建立在它之上。

## 接下来读什么

现在我们已经看过高层图景，可以继续阅读更深入介绍主要机制的章节：

- {ref}`chap_tensor_cores` 详细解释 `tcgen05` 计算和 Tensor Memory。
- {ref}`chap_tma` 介绍基于 TMA 的异步数据移动。
- {ref}`chap_async_barriers` 介绍协调这些引擎的 mbarrier 和 phase 模型。
