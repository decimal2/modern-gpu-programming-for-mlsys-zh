(chap_tmem)=
# 特殊内存：TMEM

:::{admonition} 概览
:class: overview

- TMEM 是 Blackwell 专有、由 `tcgen05` 使用的内存空间。它是每个 SM 上的二维 scratchpad，包含 128 个 Lane 行和最多 512 个 Col 列。
- `tcgen05.mma` 将其累加器写入 TMEM。Block-scaled MMA 也使用 TMEM 保存 scale factors。
- TMEM 由 Lane 和 Col 寻址。在 TIRx 布局记法中，这两个硬件轴写作 `TLane` 和 `TCol`。
- TMEM 不像寄存器那样分配。kernel 必须以 32 列为单位显式分配和释放它。
- 普通共享内存 load 和 store 无法访问 TMEM。数据通过专用的异步 `tcgen05` 指令在 TMEM、寄存器和共享内存之间移动。
:::

在 Hopper 以及更早的 GPU 上，Tensor Core ({ref}`chap_tensor_cores`) 累加器位于寄存器中。这个模型很容易推理。MMA 指令产生一个寄存器 fragment，kernel 在计算阶段保持该 fragment 存活，epilogue 稍后读取它、转换它并存储结果。

问题在于寄存器压力。寄存器是固定的 per-thread 资源。随着 MMA tile 变大，累加器 fragment 也会变大。到某个点后，累加器会挤占线程需要保存的其他值。更大的 tile 有利于 Tensor Core 吞吐，但把整个累加器保存在寄存器中会让这些更大 tile 更难使用。

Blackwell 改变了数据路径的这一部分。`tcgen05` 的累加器不必在整个计算阶段都留在寄存器中。相反，`tcgen05.mma` 会把累加器写入 Tensor Memory，或 TMEM。TMEM 是早期 NVIDIA GPU 没有的内存空间。它是 SM 上的二维 scratchpad，形状为 128 个 Lane 行乘最多 512 个 Col 列，并且作用域限定到使用它的 CTA。

这个额外的内存空间让 Blackwell 能支持更大的 Tensor Core tile，而不必强制把整个累加器放入 per-thread 寄存器。但 TMEM 不像寄存器那样自动。编译器不会简单地把它当作普通寄存器存储分配出去。kernel 必须分配 TMEM，用正确的布局寻址，用正确的指令移入移出数据，并在 CTA 完成后释放它。

## 二维地址空间

TMEM 不是扁平字节数组。它是二维地址空间。硬件把两个坐标命名为 Lane 和 Col。它有 128 个 Lane 行和最多 512 个 Col 列。每个 Col 是一个 32-bit 列。

这个形状很重要，因为 `tcgen05.mma` 会使用这种二维结构把累加器写入 TMEM。TMEM 位置由 Lane 坐标和 Col 坐标描述，而不是由单个类似共享内存的字节偏移描述。

当 kernel 在 TIRx 中声明 TMEM buffer 时，它会为该 buffer 给出覆盖这两个硬件坐标的布局。在布局记法中 ({ref}`chap_data_layout`)，我们把 TMEM Lane 轴写作 `TLane`，把 TMEM Col 轴写作 `TCol`。这些名称并不是要替代官方硬件术语。它们是布局轴名称，用于在 DSL 中显式表达 TMEM 维度。

例如，一个累加器 tile 可以写成：

```text
S[(128, N) : (1@TLane, 1@TCol)]
```

这表示该 tile 沿硬件 Lane 维度有 128 行，沿硬件 Col 维度有 `N` 列。在布局记法中，这两个维度表现为 `TLane` 和 `TCol`。该布局是直接的：相邻行沿 `TLane` 移动，相邻列沿 `TCol` 移动。下图展示了这个网格，其中硬件 Lane 沿 128 行向下，硬件 Col 横跨列方向。

![作为二维网格的 TMEM：TLane 行 × TCol 列](../img/tmem_grid.png)

核心点是 TMEM 是 tile 布局故事的一部分。它不只是 Tensor Core 的隐藏后备存储。kernel 必须命名这块内存，从中分配列，并使用与 `tcgen05` 指令读写方式匹配的布局。

## 分配

kernel 在使用 TMEM 前，必须先在其中保留空间。这与寄存器不同。寄存器由编译器分配。TMEM 由 kernel 显式分配。

分配按 CTA 进行。CTA 中的一个 warp 请求一段 TMEM 列范围。请求以 32 列为单位发出，请求列数会按硬件分配规则向上取整。分配完成后，CTA 会收到一个 base TMEM address。后续 `tcgen05` 指令使用该 base address 访问保留区域。

把 TMEM 看作有预算的 CTA 资源会很有用，很像共享内存。CTA 拥有自己分配到的 TMEM 列。kernel 决定累加器、scale factors 或临时暂存需要多少列。CTA 完成后，它必须释放这次分配。

这使 TMEM 成为 kernel 资源规划的一部分。更大的累加器 tile 可能提高 Tensor Core 吞吐，但会消耗更多 TMEM 列。Block-scaled MMA 可能需要额外 TMEM 空间来保存 scale factors。kernel 必须让这些用途适配可用 TMEM 预算，就像它必须让共享内存缓冲区适配 SMEM 预算一样。

## 读写 TMEM

普通 `ld.shared` 和 `st.shared` 指令无法访问 TMEM。TMEM 是独立地址空间，因此数据通过专用 `tcgen05` 指令移动。

有三条主要路径。

第一条路径是 `tcgen05.ld`，它把数据从 TMEM 加载到寄存器。这是 epilogue 在 MMA 阶段之后使用的路径。累加器已经在 TMEM 中产生，但 epilogue 通常需要寄存器 fragment，以便 cast、应用逐元素操作并存储最终结果。

在 DSL 层面，一次 TMEM load 分布在一个 warpgroup 上。它降低为四个 warp 级 `tcgen05.ld` 操作，每个 warp 一个。每个 warp 处理 128 个 TMEM Lane 行中的 32 个，因此四个 warp 合起来覆盖完整 Lane 维度。在布局记法中，这个完整维度就是 `TLane` 轴。

指令本身来自一个 load 形状族，例如 `.16x64b`、`.16x128b`、`.16x256b`、`.32x32b` 和 `.16x32bx2`，repeat factor 从 `.x1` 到 `.x128`。所选形状决定读取多少 TMEM 列，以及每个线程接收多少寄存器。

重要结果是寄存器 fragment 布局。对于常见 epilogue 路径，lane `l` 接收来自 TMEM 行 `l / 4` 和两列的值。这会产生与早期代际从 MMA 直接暴露出的 per-lane 累加器 fragment 同类的布局 ({ref}`chap_layout_generations`)。这种连续性很重要。它意味着即使累加器在计算阶段位于 TMEM 中，Blackwell epilogue 仍可复用已经用于 Ampere `mma` 或 Hopper `wgmma` 的寄存器级 cast 和 store 结构。

![tcgen05.ld / st 在 m8n8 fragment 中把 TMEM 累加器移动到寄存器或从寄存器移回 TMEM（lane l → row l/4，两列）](../img/tcgen05_ldst.svg)

第二条路径是 `tcgen05.st`，它把数据从寄存器存回 TMEM。这是 `tcgen05.ld` 的反方向。当线程已经持有一个寄存器 fragment 并需要把它放入 TMEM 时，会使用这条路径。例如，一些操作数或中间值可能先通过寄存器暂存，再写入 TMEM 供后续 `tcgen05` 操作使用。

第三条路径是 `tcgen05.cp`，它把数据从共享内存复制到 TMEM。这是一条批量复制路径，常用于 block-scaled MMA 中的 scale factors。在这种情况下，TMA 或普通线程代码先在共享内存中准备 scale 数据，`tcgen05.cp` 再把它移动到 Tensor Core 期望的 TMEM 布局中。

这三条路径都是异步的。`tcgen05.ld`、`tcgen05.st` 或 `tcgen05.cp` 指令都可能在数据移动完成前返回。因此，kernel 必须在消费结果或复用存储前使用正确的完成机制 ({ref}`chap_async_barriers`)。

等待路径取决于指令。`tcgen05.ld` 通过 `tcgen05.wait::ld` 完成。`tcgen05.st` 通过 `tcgen05.wait::st` 完成。`tcgen05.cp` 和 `tcgen05.mma` 一样，通过 commit group 和 `mbarrier` 完成。如果数据从一组线程交给另一组线程，kernel 可能还需要 fence，使接收线程按预期顺序看到已完成的写入。

TMEM 位于 Blackwell Tensor Core 数据路径的中间。TMA 将操作数暂存到共享内存中。`tcgen05.mma` 读取操作数并累加到 TMEM。对于 block-scaled MMA，scale factors 也可以暂存到 TMEM。计算阶段之后，`tcgen05.ld` 把累加器带回寄存器，epilogue 转换并存储最终输出。
