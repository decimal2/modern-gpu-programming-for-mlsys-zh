(chap_performance)=
# 是什么让 Kernel 变快

:::{admonition} 概览
:class: overview

- roofline 模型为 kernel 给出性能上限。这个上限由内存带宽或计算吞吐决定。
- 算术强度（arithmetic intensity）决定适用哪一个上限。它表示每移动一个字节所完成的有用算术工作量。
- 低算术强度意味着 kernel 受内存限制。主要出路是移动更少字节、更多重用数据、融合操作，或使用更小的 dtype。
- 高算术强度意味着 kernel 可能受计算限制。此时主要任务是让 Tensor Cores 保持忙碌。
- 在现代 GPU kernel 中，主要杠杆是 overlap。只要依赖图允许，TMA、Tensor Cores、epilogue 和 store 就应同时运行。
:::

kernel 的快慢只在相对于某个上限时才有意义。像 330 TFLOP/s 这样的数字本身看起来很大，但如果放在一个 dense fp16 或 bf16 Tensor Core 工作大约能维持 2 PFLOP/s 的 GPU 上，它的含义就完全不同。没有上限，就很难判断一个 kernel 是已经接近硬件极限，还是仍让芯片的大部分处于空闲。

roofline 模型给出了这个上限。它把 kernel 分成两类基本活动：移动字节和执行算术。如果 kernel 不能足够快地移动数据，内存带宽会设定限制。如果 kernel 有足够的数据重用和足够多的算术工作，计算吞吐会设定限制。

本章中的数字以 NVIDIA B200 作为贯穿示例。沿用 {ref}`chap_background` 中的约定，我们使用整数化的上限进行推理：dense fp16 或 bf16 Tensor Core 吞吐约为 2 PFLOP/s，HBM3e 带宽约为 8 TB/s。精确值取决于具体设备、时钟、功耗限制和测量设置，因此应把它们理解为数量级限制，而不是 datasheet 常量。

## Roofline 模型

每个 kernel 都会移动数据并执行算术。roofline 模型用这两条路径中较慢的一条来约束 kernel。

计算上限是硬件的最大算术吞吐。对于 B200 上的 Tensor Core GEMM，相关上限是 Tensor Core 吞吐。对于标量或 elementwise kernel，相关上限可能是 CUDA core 吞吐或另一个功能单元。

内存上限是带宽乘以算术强度。如果一个 kernel 对每个移动字节只做很少算术，内存带宽会限制性能。如果它对每个字节做很多操作，内存就不太可能成为限制因素。

基本的 roofline 界限是：

```text
attainable FLOP/s <= min(peak FLOP/s, memory bandwidth * arithmetic intensity)
```

算术强度是：

```text
arithmetic intensity = useful FLOPs / bytes moved
```

必须指定内存层级。对于 HBM roofline，字节数是 HBM 字节。对于 L2 roofline，它们是 L2 字节。对于 SMEM roofline，它们是 shared memory 字节。在本章中，默认 roofline 是 HBM roofline。

在 roofline 图上，x 轴是算术强度，以 FLOP per byte 为单位。y 轴是可达到的性能。内存屋顶是一条斜线：

```text
performance = bandwidth * arithmetic intensity
```

计算屋顶是一条水平线：

```text
performance = peak FLOP/s
```

两者在 ridge point 相交：

```text
ridge point = peak FLOP/s / bandwidth
```

对于这里使用的 B200 整数化数字：

```text
ridge point ≈ 2000 TFLOP/s / 8 TB/s
            ≈ 250 FLOP/byte
```

算术强度低于这个值的 kernel，在 HBM roofline 下受内存限制。它无法达到 Tensor Core 峰值吞吐，因为它无法每秒交付足够多字节来供给那么多算术。

算术强度高于这个值的 kernel 可能受计算限制。此时，内存流量不再是一阶限制。剩下的工作是把计算单元驱动得足够好，以接近水平屋顶。

roofline 模型有用的部分不是图本身。有用的是它告诉程序员哪个资源正在成为约束。受内存限制的 kernel 不会因为数学指令稍微更好就变快。受计算限制的 kernel 也不会因为省掉几个无关紧要的字节就变快。第一步是知道 kernel 位于 ridge 的哪一侧。

![带有示例工作负载的 B200 roofline，展示内存屋顶、计算屋顶和 ridge point](../img/roofline.png)

## 常见工作负载的算术强度

算术强度在成为实现细节之前，通常先是一个算法属性。通常在编写 kernel 之前就能做出粗略估计。

### Elementwise 和 Reduction

GELU 等 elementwise kernel，以及 RMSNorm 等 reduction 风格 kernel，会读写大张量，但每个元素只执行少量 FLOP。

它们的算术强度很低。它们位于 ridge point 的很左侧。这类 kernel 的最佳版本通常尝试接近内存带宽屋顶，而不是 Tensor Core 计算屋顶。

对于这些 kernel，重要的问题是机械性的：

```text
load 和 store 是否合并访问？
字节是否只移动了一次？
这个操作能否与 producer 或 consumer 融合？
dtype 能否更小？
TMA 或 vectorized access 能否帮上忙？
```

如果没有重用，也没有融合机会，内存屋顶就是实际上限。

### GEMM

GEMM 是相反的情况。它的算术强度会随问题规模增长，因为每个加载的 tile 都能被许多 multiply-accumulate 操作重用。

对于 `M = N = K` 的方阵 fp16 matmul，理想算术强度近似为：

```text
AI ≈ 2N^3 / (3 * 2N^2)
   = N / 3 FLOP/byte
```

这个估计假设 A 和 B 各读一次，C 写一次，beta 为零，片上重用完美，并且没有额外 metadata、padding 或冗余流量。真实 kernel 移动的数据会比这个理想模型更多。但这个估计仍然有用。

当 `N = 4096` 时：

```text
AI ≈ 4096 / 3
   ≈ 1365 FLOP/byte
```

这远在 B200 大约 250 FLOP/byte 的 ridge point 右侧。因此，在 HBM roofline 下，大型 GEMM 受计算限制。目标不只是减少 HBM 流量。目标是使用 Tensor Cores，让它们保持有数据可算，并把数据移动与计算 overlap，使计算屋顶变得可达。

这就是为什么朴素 GEMM 即使有很高算术强度也可能很慢。算法允许高性能，但实现可能让 Tensor Cores 空闲。

### Attention

Attention 介于这两个极端之间。它的算术强度取决于序列长度、head dimension、tiling、masking，以及是否 materialize 中间张量。

标准 attention 中的关键问题是 score matrix。如果 kernel 把 score matrix 写入 HBM，稍后又读回，它就会让一个大型中间结果穿过内存。Flash Attention（{ref}`chap_flash_attention`）通过把相关 tile 保留在片上，并避免这次 HBM 往返来提高算术强度。

因此，attention 优化部分是 roofline 问题，部分是调度问题。算法被改变，使更少字节进入 HBM。随后调度 kernel，使剩余的数据移动和计算发生 overlap。

## 当算术强度很低时

如果 kernel 位于 ridge 左侧，它受内存限制。Tensor Cores 或 CUDA cores 可能空闲，因为瓶颈是字节，而不是算术指令。

有两种应对方式。

第一种方式是提高算术强度。这是杠杆更大的路径，因为它可以把 kernel 推向受计算限制的区域。

最重要的技术是 fusion。低算术强度的一个常见来源，是把中间张量写入 HBM，然后在下一个操作中马上读回。融合 producer 和 consumer 可以把这个中间结果保留在寄存器、SMEM 或 TMEM 中。HBM 往返消失了。

示例包括：

```text
GEMM plus elementwise epilogue
normalization folded into a neighboring op
attention computed without materializing the full score matrix
```

第二种技术是为重用做 blocking。如果一个 tile 加载一次，并在被驱逐前使用多次，每个字节就支撑了更多算术工作。GEMM 的高算术强度正是来自这种重用。其他工作负载只要存在对 tile 的重复使用，也可以采用同样思想。

第三种技术是减少每个值的字节数。从 fp32 转为 fp16、fp8 或 fp4 会减少流量并提高每字节 FLOP。当格式需要 metadata、scale factor 或额外转换工作时，实际收益会小于原始 dtype 比例。Block-scaled fp8 和 fp4 就是例子。即便如此，更小的 dtype 通常仍是把 kernel 在 roofline 上向右移动的最直接方式之一。

第二种应对方式是接受内存屋顶，并尝试达到它。有些 kernel 没有足够工作可融合，也没有足够重用可利用。纯 copy、简单 elementwise 操作，或对大张量的 single-pass reduction，可能从根本上就是受内存限制。

在这种情况下，目标不是突破屋顶。目标是饱和它。

这意味着：

```text
move each byte once
avoid redundant reads
use coalesced or vectorized accesses
use TMA for regular bulk tiles
keep enough memory requests in flight
use smaller storage dtypes when the algorithm allows it
```

一旦受内存限制的 kernel 达到内存屋顶，进一步的计算优化就不会有帮助。想更快的唯一办法是改变算法，使其移动更少字节。

## 优化阶梯

roofline 说明了什么是可能的。它没有说明达到这个限制有多容易。

大型 fp16 GEMM 在理论上可能受计算限制。这只意味着 HBM 屋顶不是主要限制。它并不意味着任何实现都能达到 Tensor Core 屋顶。缩小差距需要正确的指令、layout、staging、synchronization 和 scheduling。

第三部分的 GEMM kernel 在 B200 上以一系列步骤展示了这一点（{ref}`chap_gemm_advanced`）。每一步保持相同的基本算法，但改变 tile 的计算或调度方式。

GEMM 阶梯中第一个大型实测跃升，是从 thread-copy tiled 路径迁移到 TMA-backed 路径。TMA 把规则的 GMEM -> SMEM tile 移动从 CTA thread 中卸载出来，让 kernel 通过硬件管理的 bulk copy 供给 Tensor Cores。

在第一次跃升之后，主要改进来自 overlap 和 scheduling。TMA 把未来 tile 带入 shared memory。`tcgen05.mma` 异步运行。epilogue 排空之前的结果。Software pipelining 和 warp specialization 安排这些组成部分，使硬件引擎同时处于活动状态。

也没有规则要求每个中间步骤本身都必须更快。warp specialization 这样的步骤可能暂时把资源花在一种结构上，而这种结构不会立即改善数字。如果它启用了更简单结构无法表达的后续 overlap，它仍然可能是正确步骤。

![B200 上的 GEMM 优化旅程：从同步 tiled baseline 到 TMA、warp specialization、CTA cluster 和 multi-consumer execution 的实测点](../img/gemm_perf.png)

## Overlap 是主要杠杆

一旦 GEMM 受计算限制且已经使用 Tensor Cores，剩余差距通常来自空闲时间。

一个简单 kernel 可能这样做：

```text
load tile k
compute tile k
store tile k
load tile k + 1
compute tile k + 1
store tile k + 1
```

这种调度会让硬件空闲。load 运行时，Tensor Core 等待。Tensor Core 运行时，copy engine 可能空闲。store 排空时，两者都可能在等待。

流水化 kernel 会尝试把独立阶段放在一起运行：

```text
load tile k + 1
compute tile k
store tile k - 1
```

这是本书后续使用的 Blackwell kernel 结构背后的核心思想。TMA 处理异步数据移动。`tcgen05.mma` 处理异步 Tensor Core 工作。epilogue 和 store 处理输出侧。`mbarrier` 对象连接各阶段，使每个 consumer 只在真正需要其数据时等待。

重点不是移除依赖。重点是围绕依赖进行调度。tile `k` 的 MMA 直到 tile `k` 加载完成才能开始。tile `k` 的 epilogue 直到 tile `k` 的 MMA 完成才能读取 accumulator。但 tile `k + 1` 的 load 通常可以在 tile `k` 的 MMA 进行时运行，tile `k - 1` 的 store 通常也能同时排空。

这就是后续许多章节聚焦异步机制的原因：

```text
TMA for global memory to shared memory movement
mbarriers for load completion and resource handoff
tcgen05 for asynchronous Tensor Core compute
TMEM for long-lived accumulators
warp specialization to separate producer and consumer roles
clusters for larger cooperative tiles and multicast
```

它们是不同机制，但服务同一个调度目标：让有用工作同时在多条硬件路径上运行。

## Occupancy 和资源压力

overlap 不是唯一的延迟隐藏机制。更老也更通用的机制是 occupancy。

occupancy 是 SM 上驻留的工作量。如果一个 warp stall，调度器可以运行另一个 ready 的 warp。它通过保持一池可用的独立 warp 来隐藏延迟。

occupancy 受每个 SM 的资源限制。主要限制包括寄存器、shared memory、warp slot 和 CTA slot。一个 kernel 如果每个 thread 使用很多寄存器，或每个 CTA 使用大量 shared memory，就可能因为只有少数 CTA 或 warp 能放入 SM 而具有低 occupancy。

许多现代 Tensor Core kernel 会有意以降低 occupancy 的方式消耗资源。多阶段 shared memory 流水线消耗 SMEM。大型 register fragment 消耗寄存器。TMEM 分配消耗 Tensor Memory 容量。warp specialization 可能为 producer 或 consumer 角色保留整个 warp。

这种交换是有意为之。这些 kernel 不是通过让许多无关 warp 驻留来隐藏延迟，而是在较少驻留 CTA 内通过显式 overlap 隐藏延迟。低 occupancy kernel 只要它的流水线能让 TMA、Tensor Cores 和 store 保持忙碌，仍然可以很快。

两种方法没有哪一种总是更好。有些 kernel 需要高 occupancy，因为它们有不规则内存访问或有限的显式 overlap。另一些 kernel 需要深度 staging 和 specialization，因为这是高效供给 Tensor Core 的唯一办法。正确的问题不是 occupancy 是否高。正确的问题是活跃硬件单元是否保持忙碌。

## 这对后续内容的价值

本书剩余部分会反复回到同一套诊断：

```text
这个 kernel 位于哪条 roof 之下？
哪个资源正在成为瓶颈？
哪项改变能让 kernel 更接近那条 roof？
```

对于受内存限制的 kernel，答案通常是更少字节和更好的带宽利用。这意味着 fusion、coalescing、vectorized access、适用时使用 TMA，以及更小 dtype。

对于受计算限制的 GEMM，答案是先使用 Tensor Cores，然后做 overlap。kernel 必须 stage operand，发出异步 MMA 工作，让流水线保持充满，并在不阻塞计算路径的情况下排空结果。

对于 Flash Attention，第一步是通过把 score 和 probability tile 保留在片上来提高算术强度。之后，它使用与 GEMM 相同的 overlap 工具：tiled data movement、shared memory staging、异步计算，以及谨慎的资源交接。

这给优化提供了一套实用流程。估计算术强度。定位 roof。判断 kernel 是受内存限制还是受计算限制。然后优化真正设定上限的资源。

如果没有这一步，kernel 优化就会变成猜测。有了它，每个改动都有理由：要么提高算术强度，要么让内存路径更接近带宽峰值，要么减少计算屋顶之下的空闲时间。
