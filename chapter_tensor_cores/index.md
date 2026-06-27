(chap_tensor_cores)=
# Tensor Cores：`tcgen05`

:::{admonition} 概览
:class: overview

- `tcgen05` 是 Blackwell 的 Tensor Core 指令族。它的 MMA 指令以协作方式执行 tile 级矩阵乘加工作，并由一个被选出的线程提交该指令。
- 累加器位于 TMEM 中，而不是寄存器中。epilogue 稍后用 `tcgen05.ld` 将它带回寄存器。
- `cta_group::1` 和 `cta_group::2` 控制是一个 CTA 还是两个 CTA 协作执行 MMA。这个选择也会改变 M 维度映射到 TMEM 的方式。
- Block-scaled MMA 模式（例如 `mxfp8` 和 `nvfp4`）会增加 scale-factor 操作数。数据操作数位于 SMEM 中，而 scale factors 通过 TMEM 暂存。
:::

密集线性代数是现代 GPU 大部分有效工作发生的地方。普通 CUDA core 矩阵乘法无法接近芯片标称峰值 ({ref}`chap_background`)。高速 GEMM 和 attention kernel 通过用正确的 tile 形状、布局和同步来供给 Tensor Core，才能达到这个峰值。

自 Volta 以来，基本操作在精神上没有改变。Tensor Core 消费矩阵 tile，将它们相乘，并累加结果。代际变化的是操作如何发出、操作数如何布局，以及累加器位于哪里。

Blackwell 对最后一部分做了很大改变。`tcgen05` 的累加器不再作为长生命周期的寄存器 fragment 保存。它会写入 Tensor Memory，或 TMEM ({ref}`chap_tmem`)。这一个改变会影响整个 kernel。MMA 写入 TMEM。完成状态以异步方式跟踪。epilogue 稍后从 TMEM 中加载累加器，并把它转换回自己需要的寄存器 fragment，以便做转换和 store。

本章聚焦计算指令本身。TMA ({ref}`chap_tma`) 负责把操作数移动到 SMEM。TMEM 负责保存累加器和一些 scale-factor 操作数。`tcgen05.mma` 是位于这两种内存移动之间的 Tensor Core 操作。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/tcgen05_intro.html" title="tcgen05 and Tensor Memory" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：`tcgen05` 累加器行为。切换 A 或 B 的转置，选择输出宽度 `N`，并逐步执行 `K` 次迭代，观察 partial sums 在 TMEM 中累加。*

## `tcgen05` MMA

`tcgen05` MMA 是 Blackwell Tensor Core 的矩阵乘加指令。它是一条协作指令。工作为一个 warpgroup 执行，在某些模式下还可以涉及同一 cluster 中的两个 CTA。该指令不是由每个线程独立发出。一个被选出的线程代表参与组提交该操作。

把 MMA 拆成三个问题会更容易理解。

第一个问题是谁参与协作。普通模式使用一个 CTA，写作 `cta_group::1`。更大的模式使用 cluster 中的两个 CTA，写作 `cta_group::2`。在两种情况下，该指令都表示对一个 tile 执行一次 Tensor Core 操作，而不是由一个线程执行的标量操作。

第二个问题是操作数和结果位于哪里。数据操作数通常位于 SMEM 中。一些变体也可以从 TMEM 读取 A 操作数。累加器写入 TMEM。操作数布局必须匹配 Tensor Core 的期望，包括数据操作数使用的 swizzled 共享内存布局 ({ref}`chap_data_layout`)。

第三个问题是如何观察完成状态。`tcgen05.mma` 是异步的。发出 MMA 并不意味着乘加已经完成。指令在操作被提交后返回，而 Tensor Core 会继续运行。kernel 使用 commit group 和 `mbarrier` 来获知结果何时准备好 ({ref}`chap_async_barriers`)。

这种异步行为使 overlap 成为可能。高速 kernel 不会发出 MMA 后立刻停住等待它完成。它可以发出 MMA，开始准备后续 tile，并且只在真正需要结果时等待。代价是每次交接都必须显式完成。如果 epilogue 在 MMA completion barrier 触发前读取 TMEM，那就是读得太早。

## 累加器位于 TMEM 中

在 Ampere 和 Hopper 上，累加器以寄存器形式暴露给程序。MMA 产生一个 per-lane register fragment，epilogue 直接消费该 fragment。这很简单，但会把累加器大小绑定到每个线程的寄存器预算上。

Blackwell 打破了这种绑定。`tcgen05.mma` 把累加器写入 TMEM，这是 Blackwell 中作用域限定到 CTA 的内存空间。累加器可以在计算阶段一直留在 TMEM 中，epilogue 稍后使用 `tcgen05.ld` 将它加载回寄存器。

这会改变 kernel 的形状。寄存器 fragment 在边界处仍然重要。epilogue 仍然需要寄存器，以便转换、应用逐元素工作并存储结果。但长生命周期的累加器状态不再是寄存器分配问题。它变成了 TMEM 分配和布局问题 ({ref}`chap_tmem`)。

这就是为什么必须一起理解 `tcgen05` 和 TMEM。MMA 指令决定计算哪个 tile。TMEM 决定累加器落在哪里。epilogue 必须使用匹配的加载路径，以它期望的寄存器布局恢复累加器。

## `cta_group::1` 和 `cta_group::2`

`tcgen05` MMA 可以在 `cta_group::1` 或 `cta_group::2` 模式下运行。

在 `cta_group::1` 中，一个 CTA 拥有该 MMA。它的操作数位于该 CTA 的 SMEM 中，累加器写入该 CTA 的 TMEM。

在 `cta_group::2` 中，一个 cluster 内的两个 CTA 协作处理一个 MMA tile。每个 CTA 都有自己的 SMEM 和自己的 TMEM。累加器不是存储在跨两个 CTA 的一块物理 TMEM 区域中。它被拆分到两个 CTA 上，每个 CTA 保存自己的部分。偶数 CTA 发出指令，并为这对 CTA 提交 completion barrier。

这个选择很重要，因为它改变了逻辑累加器 tile `C(M, N)` 映射到 TMEM 的方式。TMEM 有 128 个硬件 Lane 行，以及最多 512 个硬件 Col 列。在 TIRx 布局记法中，这些轴写作 `TLane` 和 `TCol`。MMA 模式决定 `C` 的行和列如何放置到这些 TMEM 轴上。

有四种有用的情况需要记住。

下图沿用 demo 的颜色约定：紫色表示 SMEM 操作数，橙色表示 TMEM 累加器状态，绿色表示 Tensor Core MMA 路径。CTA 身份通过标签和位置展示，而不是改变这些硬件颜色。

### `cta_group::1`, `M = 128`

这是最简单的情况。一个 CTA 计算一个 128 行 tile。TMEM 也有 128 个 Lane 行。因此映射是直接的：累加器的行 `m` 映射到 Lane `m`，N 维度映射到 TMEM 列。

结果填满 128 个 Lane 行乘 N 个 Col 列。这是基准图。CTA 在 SMEM 中拥有 A 和 B，并在自己的 TMEM 中拥有完整累加器 tile。

![cta_group::1，M=128：行 m 直接映射到 TMEM Lane m](../img/mma_cg1_m128.svg)

### `cta_group::1`, `M = 64`

当 `M = 64` 时，累加器只有 64 行，但 TMEM 仍有 128 个 Lane 行。硬件并不会简单地把第 0 到 63 行打包进第 0 到 63 个 lane。相反，它会把这些行分散到 128 个 lane 中的四段 16 行 run。

第 0 到 15 行进入第 0 到 15 个 lane。第 16 到 31 行进入第 32 到 47 个 lane。第 32 到 47 行进入第 64 到 79 个 lane。第 48 到 63 行进入第 96 到 111 个 lane。

这会在第 16 到 31、48 到 63、80 到 95 以及 112 到 127 个 lane 留下空隙。这些空隙是有意的。使用不同的 lane 对齐方式时，另一个独立的 `M = 64` MMA 可以占据互补 lane。这让两个较小的 M tile 能共享 128-lane TMEM 结构，而不会互相踩踏。

N 维度仍然映射到 TMEM 列。唯一不寻常的部分是 M 行在 Lane 上的放置方式。

![cta_group::1，M=64：四段 16 行 run，Lane stride 为 32，为另一个对齐的 M=64 tile 留出空间](../img/mma_cg1_m64.svg)

### `cta_group::2`, `M = 256`

当 M 维度大于一个 CTA 能自然容纳的大小时，MMA 可以使用 `cta_group::2`。对于 `M = 256`，拆分是直接的。CTA 0 保存第 0 到 127 行。CTA 1 保存第 128 到 255 行。

每个 CTA 使用自己的 TMEM Lane 第 0 到 127 行以及完整 N 列。从物理上看，这是两个独立的 128 行 TMEM 区域，每个 CTA 一个。从逻辑上看，它们形成一个 256 by N 的累加器 tile。

每个 CTA 还提供与自己 M 行对应的 A 部分。B 按模式要求对两个 CTA 都可用。偶数 CTA 负责发出 MMA，并为这对 CTA 提交 completion barrier。

这是 {ref}`chap_gemm_advanced` 中 two-CTA cluster GEMM 使用的模式。

![cta_group::2，M=256：M 在两个 CTA 间连续拆分，每个 CTA 128 行](../img/mma_cg2_m256.svg)

### `cta_group::2`, `M = 128`

`cta_group::2`, `M = 128` 模式仍然使用两个 CTA，但 M 维度更短。由于总共只有 128 行，每个 CTA 接收 64 个 M 行。

剩余 lane 容量用于打包 N 维度。在每个 CTA 内，N 的一半占据第 0 到 63 个 lane，另一半占据第 64 到 127 个 lane。这样即使每个 CTA 只拥有 64 行 M，它也能使用全部 128 个 Lane 行。

因此拆分有两个部分。M 在 CTA 对之间拆分，每个 CTA 64 行。随后 N 在每个 CTA 内拆分到 TMEM Lane 行的下半部分和上半部分。

![cta_group::2，M=128：每个 CTA 64 个 M 行，N 的两半堆叠在较低和较高的 Lane 半区](../img/mma_cg2_m128.svg)

在这些模式中，原则相同。`tcgen05.mma` 计算一个逻辑累加器 tile，但该 tile 必须放入物理的 128 Lane、最多 512 Col 的 TMEM 空间中。模式和 M 形状决定这种放置方式。kernel 的其余部分在稍后读回累加器时必须使用同样的映射。

对于这里的 kernel，TMEM 中的累加器通常是 f32。这是常见的高精度路径。它不是唯一可能的累加器类型。`.kind::f16` 路径可以用 f16 累加。

## 操作数放置

对于密集 MMA 模式，A 和 B 在 MMA 运行前准备在 SMEM 中。TMA 负责把全局内存 tile 移动到 SMEM。kernel 会把这些 SMEM tile 排列成 Tensor Core 期望的布局，包括任何必需的 swizzle。

累加器 C 写入 TMEM。这是与早期代际的主要区别。epilogue 不会直接收到 MMA 指令输出的累加器。它必须用 `tcgen05.ld` 从 TMEM 显式加载。

在 `cta_group::1` 中，一个 CTA 提供操作数并拥有累加器。在 `cta_group::2` 中，每个 CTA 从自己的 SMEM 提供自己那一侧的操作数，并拥有累加器在自己 TMEM 中的部分。当 A 按 M 拆分时，每个 CTA 保留自己 M slice 对应的 A 行。B 按模式共享，因为两个 M slice 都要与同一个 N by K tile 相乘。

阅读 kernel 时，这种分离很重要。SMEM 放置回答 Tensor Core 如何读取 A 和 B。TMEM 放置回答累加器去哪里。两种布局由 MMA 模式关联，但它们不是同一个内存空间，不能互换看待。

## Block-Scaled MMA

密集模式直接从 SMEM 读取数据操作数，并累加到 TMEM 中。Block-scaled MMA 会增加两个操作数：A 和 B 的 scale-factor tensors。

这用于 `mxfp8` 和 `nvfp4` 等极低精度格式。低精度格式效率很高，但动态范围很小。单一全局 scale 通常过于粗糙。如果 scale 为最大值选择，较小值会损失精度。如果 scale 为较小值选择，较大值可能会裁剪。

Block scaling 通过为小的 K block 分配 scale factors 来解决这一点。一组连续 K 元素共享一个 scale。MMA 在概念上用对应 scale 反量化每个 block，然后把乘积累加到累加器类型中。

对于 A 和 B，这引入了两个 scale-factor tensors：

```text
SFA(M, SFK)
SFB(N, SFK)
```

其中 `SFK = K / B`，`B` 是沿 K 方向的 block size。

确切 block size 取决于格式。关键点是 scale 轴以更粗粒度跟随 K。每个 scale factor 描述一个 K 值 block，而不是单个元素，也不是整个矩阵。

数学形状是：

```text
acc += (Aq * scale_a) * (Bq * scale_b)
```

其中 `Aq` 和 `Bq` 是量化后的低精度值，scales 在累加前恢复它们的近似幅度。

scale dtype 也很重要。使用 `e8m0` scales 时，每个 scale 实际上是 2 的幂。使用 `e4m3` scales 时（如 `nvfp4` 所用），scale 是一个小浮点值，可以表示 2 的幂之间的值。

## Scale Factors 位于哪里

Block-scaled `tcgen05.mma` 与密集 MMA 有一个重要的放置规则差异：scale factors 从 TMEM 读取。

数据操作数 A 和 B 仍然暂存在 SMEM 中。scale factors SFA 和 SFB 通过 TMEM 暂存。由于 TMA 加载到 SMEM，scale factors 通常需要额外一步。kernel 先把它们加载到 SMEM，然后用 `tcgen05.cp` 从 SMEM 复制到 TMEM。只有当 scale factors 位于 TMEM 中后，block-scaled MMA 才能读取它们。

这使 scale factors 具有不同于数据操作数的移动路径：

```text
A, B:     global memory to SMEM, then MMA reads SMEM
SFA, SFB: global memory to SMEM, then tcgen05.cp copies SMEM to TMEM, then MMA reads TMEM
```

scale factors 的 TMEM 布局很紧凑。一个 128 行 scale vector 可以打包进 32 个 Lane 行，lane 位置基于 `r % 32` 映射，列方向基于 `r / 32` 映射。随后数据可以广播到读取完整 128 Lane 空间的四个 warp ({ref}`chap_layout_generations`)。

这是为什么 TMEM 布局必须显式的一个好例子。累加器布局和 scale-factor 布局都在 TMEM 中，但它们不是同一种布局。累加器使用 MMA 输出映射。scale factors 使用 block-scaled MMA 期望的紧凑布局。

## `cta_group::2` 中的 Scale Factors

在 two-CTA 情况下，scale factors 跟随它们所缩放的数据。

SFA 缩放 A。由于 A 按 M 在 CTA 对之间拆分，SFA 也按 M 拆分。每个 CTA 保存与自己的 A 行对应的 SFA 行。

SFB 缩放 B。由于两个 CTA 都与同一个 B tile 相乘，SFB 必须对两个 CTA 都可见。实践中，这意味着 SFB 会在 CTA 对之间 multicast。

这就是 block-scaled cluster GEMM 中常见加载模式的来源。SFA 按每个 CTA 加载，使用该 CTA 自己 M slice 的 mask。SFB 广播给这一对 CTA，因为两个 CTA 都需要同一份 N 侧 scale factors。

![Block-scaled MMA 放置：A 和 B 打包在 SMEM 中；SFA、SFB 和 C 位于 TMEM 中，其中 SFA 按 M 在 CTA 间拆分，SFB 在 CTA 对之间 multicast](../img/mma_block_scaled.svg)

## 保持 MMA 契约匹配

一个 Blackwell GEMM tile 会经过若干专用路径。

TMA 将 A 和 B 从全局内存带入 SMEM。对于 block-scaled 模式，它还会把 scale factors 带入 SMEM。需要时，`tcgen05.cp` 将这些 scale factors 移动到 TMEM。`tcgen05.mma` 读取其操作数，在 Tensor Core 上异步运行，并累加到 TMEM。completion barrier 告诉 kernel 该累加器何时准备好。epilogue 随后使用 `tcgen05.ld` 从 TMEM 把累加器加载回寄存器，并存储最终输出。

跨这些路径，kernel 必须保持三个契约匹配：SMEM 操作数布局、TMEM 累加器或 scale-factor 布局，以及让下一个消费者安全运行的异步完成信号。
