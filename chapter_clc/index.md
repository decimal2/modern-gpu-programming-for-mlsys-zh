(chap_clc)=
# 进阶：Cluster Launch Control

:::{admonition} 概览
:class: overview

- persistent kernel 会让固定数量的 CTA 或 CTA cluster 常驻（通常按每个 SM 大致有一个 active work owner 来定大小，但不依赖有保证的 1:1 映射），并让它们循环处理许多输出 tile，而不是为每个 tile 启动一个 CTA。
- Cluster Launch Control 是 Blackwell 的硬件机制，允许一个常驻 cluster 在运行时请求另一个 tile。它是一条围绕两条 PTX 指令构建的硬件 work-stealing 路径：一条指令请求工作，另一条读取请求是否成功。
- 主要收益是更好的尾部行为。当 tile 成本不均匀，或者 tile 数量不能被可用 SM 均匀整除时，提前完成的 CTA 可以拉取更多工作，而不是空闲等待。
:::

persistent GEMM 不会把 CUDA grid 视为固定的一 tile 一个 CTA 启动。相反，它启动较少数量的长生命周期 CTA 或 CTA cluster。每个 CTA 或 cluster 计算一个 tile，前进到另一个 tile，再次计算，并持续执行直到输出空间完成。这是 {ref}`chap_gemm_advanced` 中逐步构建的执行模式。

一旦 kernel 是 persistent，主要调度问题就变得简单：CTA 或 cluster 完成当前 tile 后，下一个 tile 从哪里来？

最简单的答案是静态公式。例如，kernel 可以从 CTA id 计算 tile 坐标，然后按 grid stride 前进。这很容易实现，并且当所有 tile 成本大致相同、tile 数量在 GPU 上均匀分布时效果很好。但调度是在工作实际运行前决定的。如果少数 tile 花费更久，或者最后几个 tile 分配不均，一些 SM 会提前完成自己的份额，而另一些 SM 仍在处理尾部工作。

Cluster Launch Control，简称 CLC，改变了这种调度模型。persistent cluster 不再预先决定整个分配，而是可以向硬件 grid scheduler 请求另一个尚未启动的 cluster 的工作。如果请求成功，当前 cluster 接管那个 cluster 坐标，并计算对应 tile。如果请求失败，则没有更多工作可 steal，loop 退出。

这与 thread block clusters 本身不是同一件事。Thread block clusters（一起启动的 CTA，具有 cluster-level 同步和对 distributed shared memory 的访问能力）是在 Hopper 中引入的 ({ref}`chap_background`)。CLC 是 Blackwell 增加的机制，它让这些 cluster 坐标上的调度变成动态。cluster 已经是启动单位；CLC 允许一个已经运行的 cluster 取消一个 pending launch，并继承其坐标。

## 两条指令

Cluster Launch Control 通过两条 PTX 指令暴露。第一条指令向 grid scheduler 发送异步请求。第二条指令读取响应。

请求指令是 `clusterlaunchcontrol.try_cancel.async`。

一次 `try_cancel` 会请求 scheduler 取消某个 pending cluster 的启动，并把该 cluster 的坐标返回给调用者。响应会作为 16-byte record 写入共享内存。由于请求是异步的，该指令不会等待响应到达。相反，完成状态会通过 `mbarrier` 报告，使用与 TMA 相同的 barrier-and-phase 模型。

这是一个重要细节，因为它意味着 CLC 没有引入新的等待模型。kernel 发出请求，将它与一个 barrier 关联，稍后在读取响应前等待该 barrier。响应到达通过带 byte-count completion 的 barrier 发出信号，与其他异步硬件操作采用相同的大体风格（见 {ref}`chap_async_barriers`）。

barrier 触发后，kernel 使用 query 指令。

第一个 query 是 `clusterlaunchcontrol.query_cancel.is_canceled`。它返回一个 predicate，告诉 kernel 取消是否成功。true predicate 表示 scheduler 找到了一个 pending cluster launch，将其取消，并返回了它的坐标。false predicate 表示没有剩余 pending work 可取。

只有当 `is_canceled` 为 true 时，kernel 才应该读取坐标。它通过 `clusterlaunchcontrol.query_cancel.get_first_ctaid` 来完成，该指令提取被取消 cluster 的 first CTA id。这个 CTA id 是一个坐标向量，通常读作 `(x, y, z)`，kernel 将其解码成接下来应该计算的输出 tile。

这个协议中没有数值型 sentinel tile id。kernel 根据 predicate 分支。如果 predicate 为 true，坐标有效。如果 predicate 为 false，work-stealing loop 完成。

从底层看，这种形状直接来自 CLC 正在做的事情。硬件不是从软件队列中分配一个抽象任务。它是在取消一个尚未发生的 cluster launch。因此，成功响应包含真实的 cluster 坐标。失败响应只意味着 launch queue 已经耗尽。

## Work-Stealing Loop

有了这两条指令，persistent scheduler 变成一个短 loop。

在 loop 中任意时刻，cluster 都有一个它负责计算的 tile。在开始该 tile 之前，它会为下一个可能的 tile 发送一次 `try_cancel` 请求。该请求异步运行。当 scheduler 处理该请求时，cluster 计算当前 tile。

当前 tile 完成后，cluster 等待与 `try_cancel` 响应关联的 `mbarrier`。响应准备好后，它调用 `query_cancel.is_canceled`。如果 predicate 为 true，它调用 `query_cancel.get_first_ctaid`，解码返回坐标，并将其用作下一个 tile。如果 predicate 为 false，则没有更多工作剩余，cluster 退出。

用代码形状表示，该 loop 是：

1. 为一个可能的下一个 tile 发出 `try_cancel`；
2. 在请求进行中计算当前 tile；
3. 等待 response barrier；
4. 查询取消是否成功；
5. 要么用返回的坐标继续，要么退出。

请求的放置位置让这个 loop 有价值。cluster 不会等到完成当前 tile 后才请求更多工作。它先请求，然后计算。这会让 scheduler 请求与有用工作 overlap。到当前 tile 完成时，下一个 tile 的答案通常已经可用。

这与 persistent kernel 在其他地方使用异步复制和 tensor-core barrier 的基本原因相同。kernel 避免把长延迟操作直接放在关键路径上。CLC 把同样思想应用到 tile 调度：提前请求下一个工作单元，计算当前单元，然后在需要时消费调度结果。

## 与 Persistent GEMM 的关系

{ref}`chap_gemm_advanced` 中的 persistent GEMM 在主 walkthrough 中使用静态 scheduler。静态 scheduler 更容易解释，因为下一个 tile 可以直接从 loop 状态计算出来。例如，`ClusterPersistentScheduler2D` 这样的 scheduler 可以用覆盖输出 tile 空间的 grid-stride pattern 分配 tile。

CLC 是这种静态分配的动态替代。外层 loop 保持不变：每个常驻 cluster 反复计算一个输出 tile，然后前进到另一个 tile。改变的是下一个 tile 的来源。使用静态 scheduler 时，下一个 tile 由公式计算。使用 CLC 时，下一个 tile 由硬件 work stealing 返回。

这种差异在 launch 尾部最重要。在静态 schedule 中，剩余工作可能分布不均。一些 SM 可能耗尽已分配 tile，而另一些 SM 仍有多个 tile 要处理。使用 CLC 时，提前完成的 cluster 会请求另一个 pending cluster 坐标。只要 launch queue 中还有工作，提前完成者就会继续拉取更多 tile。

当 tile 成本不均匀时，这也很重要。一些 GEMM tile 可能因为边界、mask、sparsity、grouped scheduling 或围绕主矩阵乘法融合的工作而走不同路径。静态 schedule 假设在观察到这些成本之前，tile 分配已经足够好。CLC 不需要这个假设。它只在 cluster 变为可用后才分配更多工作。

因此在 TIRx 中，CLC 可以暴露为动态 tile scheduler。编程模型不需要改变 tile 的计算方式。tile body 仍然是静态 scheduler 使用的同一个 persistent GEMM body。scheduler 从“用公式计算我的下一个 tile 坐标”变成“向硬件请求下一个可用 cluster 坐标”。结果是同样的 persistent loop，但使用硬件驱动的工作分配，而不是固定的 launch-time schedule。
