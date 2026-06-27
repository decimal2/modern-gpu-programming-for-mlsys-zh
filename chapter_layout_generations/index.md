(chap_layout_generations)=
# 跨 GPU 代际的 Tensor Core Operand Layout

:::{admonition} 概览
:class: overview

- 在 Ampere、Hopper 和 Blackwell 上，Tensor Core 仍执行同一个高层操作：`D = A B + C`。
- 代际之间变化的是 operand 如何到达 Tensor Core、支持哪些 tile shape 和 dtype，以及 accumulator 位于何处。
- Ampere 使用 warp 级 register fragment。Shared memory tile 通过 `ldmatrix` 加载到 fragment 中，accumulator 留在寄存器里。
- Hopper 允许 `wgmma` 通过 matrix descriptor 直接从 shared memory 读取 operand。descriptor 指明 Tensor Core 期望的 shared-memory swizzle format。
- Blackwell 保留 shared-memory operand 路径，但把 accumulator 移入 TMEM。Block-scaled MMA 还通过 TMEM stage 它的 scale factor。
- 两个内存约束跨所有代际都存在：global memory coalescing 和 shared memory bank conflict。
:::

从远处看，Tensor Core 操作很稳定。它把 A 和 B 的 tile 相乘，加上 accumulator C，并产生 D。自 Volta 以来，这种形式一直相同。

围绕这个操作的细节并没有固定不变。在某一代上很快的 kernel，到下一代可能变慢。使用错误 layout 的 kernel 也可能算出错误答案，即使逻辑数学仍然写作 `D = A B + C`。原因是 Tensor Core 消耗的不是抽象矩阵。它消耗的是具有非常具体硬件 layout 的 operand。

本章沿着三代 GPU 追踪这个 layout contract。Ampere 通过 warp 级 register fragment 暴露 Tensor Core。Hopper 把输入 operand 移到 shared memory descriptor。Blackwell 保留 shared memory operand，但把 accumulator 移入 TMEM。操作仍然是 matrix-multiply-accumulate，但进入和离开 Tensor Core 的路径每一代都在变化。

{ref}`Data Layout <chap_data_layout>` 章节中的 layout 记法，是我们用来描述这些 contract 的语言。Blackwell TMEM 的细节会在 {ref}`chap_tmem` 单独介绍。

## 两个从未消失的约束

在 Tensor Core 参与之前，两个普通内存约束就已经塑造了 GPU kernel 的 layout。

第一个是 global memory coalescing。当一个 warp 的 32 个 lane 发出 global memory load 时，内存系统希望地址落入少量连续且对齐的 memory segment。如果地址分散，warp load 就会变成多次 memory transaction。同样的逻辑数据移动会消耗更多带宽和更多时间。

第二个是 shared memory bank conflict。Shared memory 被划分为 32 个 bank。如果一个 warp 中的 lane 访问映射到同一个 bank 的不同地址，这些访问就无法同时服务。硬件会把它们串行化。因此，一个作为扁平 shared memory array 看起来无害的 layout，可能因为它的 bank pattern 而变慢。

Swizzling 是修复 shared memory 侧问题的常用方法。逻辑 tile 保持不变，但物理地址映射被置换，使访问 pattern 分散到各个 bank，而不是堆叠到某一个 bank 上。

这两个约束即使对从不使用 Tensor Cores 的 kernel 也适用。Tensor Core kernel 会增加第三个约束：operand 必须按 Tensor Core 指令本身期望的 layout 排列。本章剩余部分讨论这个第三个约束如何随 Ampere、Hopper 和 Blackwell 变化。

## Ampere：跨 Warp Lane 的 Register Fragment

在 Ampere 级 GPU 上，主要 Tensor Core 指令是 warp 级 `mma.sync.aligned.m16n8k*` 系列。重要事实是该指令读写数据的位置：寄存器。

A、B 以及 C 或 D accumulator 都是分布在一个 warp 的 32 个 lane 上的每线程 register fragment。Shared memory 只是 staging area。在 MMA 运行之前，operand tile 必须从 shared memory 移动到该指令所期望的精确 register fragment layout。

数据路径如下：

```text
SMEM to registers with ldmatrix
registers to registers with mma.sync
registers back to SMEM with ordinary stores
```

Ampere layout 的大部分故事都来自这条路径。kernel 必须以一种能高效加载的形式把 tile 存入 shared memory，然后使用 `ldmatrix` 生成 `mma.sync` 所需的 register fragment。

## Ampere Tensor Core 期望什么

Ampere Tensor Core 读取由 8 by 8 subtile 单元构成的 register fragment。这些单元是 `ldmatrix` 加载、MMA 消耗的单位。

以 `mma.m16n8k16`、fp16 或 bf16 输入、fp32 accumulation 为具体例子。accumulator tile 的 shape 是 `16 by 8`。它以固定 pattern 分布在 32 个 lane 上。

对于 C 或 D accumulator，lane `l` 持有以下行：

```text
l / 4
l / 4 + 8
```

以及以下列：

```text
2 * (l % 4)
2 * (l % 4) + 1
```

因此，每个 lane 拥有四个 fp32 accumulator value：来自两个 8-row half 的两行，与两个相邻列交叉组合。四个连续 lane 覆盖一行的八列。

A operand 使用相同的 M 侧 row carve。K 维度分布在 `l % 4` 以及该 lane 持有的寄存器上。对于 fp16 或 bf16，每个 32-bit register pack 两个 K value。

B operand 使用匹配的 K placement，并把 N 侧分散到 lane group 和寄存器上。

精确细节会随 instruction shape 和 dtype 变化，但原则固定。Tensor Core 期望一个特定的 per-lane register fragment。如果值不在这些寄存器的这个 pattern 中，该指令就会相乘错误元素。

在 layout 记法中，m8n8 fragment 就是那种用命名 lane axis 书写的 pattern，例如：

```text
S[(8, 4, 2) : (4@laneid, 1@laneid, 1@m)]
```

两个 `laneid` iter 一起描述行和列片段如何跨 lane 分散，而最后的 `m` component 描述每个 lane 的 register slot。

## `ldmatrix`：从 Shared Memory 到 Register Fragment

`ldmatrix` 是 Ampere 上连接 shared memory 和 Tensor Core register fragment 的指令。它是 warp-collective load。一条指令会把一个或多个 8 by 8 16-bit matrix 从 shared memory 移到 `mma.sync` 期望的 distributed register layout 中。

指令形式是：

```text
ldmatrix.sync.aligned.m8n8.x1.shared.b16
ldmatrix.sync.aligned.m8n8.x2.shared.b16
ldmatrix.sync.aligned.m8n8.x4.shared.b16
```

并可带一个可选的 `.trans` qualifier。

`.x1`、`.x2` 和 `.x4` 形式分别加载一个、两个或四个 8 by 8 matrix。row base address 由 lane 提供。对于 matrix `m` 和 row `r`，base address 来自 lane `m * 8 + r`。这意味着 `.x1` 使用 lane 0 到 7 作为 row address，`.x2` 使用 lane 0 到 15，`.x4` 使用 lane 0 到 31。

结果直接落入 MMA fragment。对于基本的 8 by 8 情况，lane `l` 接收 Tensor Core 所期望的 row 和 column pair。普通的 per-lane `ld.shared` 指令循环必须手动复现这种 scatter。`ldmatrix` 则把 shared-memory-to-fragment 重排作为一条 warp-collective 指令完成。

`.trans` 形式会在加载时 transpose 每个 8 by 8 matrix。当 operand 以与 MMA 指令期望相反的方向存储时，会使用它。

![ldmatrix 把一个 8x8 shared memory tile 加载到 warp register fragment 中；Ampere 上的反方向使用普通 store，专用 stmatrix 指令会在 Hopper 之后出现](../img/ldstmatrix.svg)

## 写回 Ampere Fragment

`mma.sync` 完成后，accumulator 仍然是 register fragment。epilogue 必须把这个 fragment 移出。

在 Ampere 上，没有专门的 `ldmatrix` 反向指令。kernel 使用普通 per-thread store，有时会在 store 前使用 warp shuffle 或本地重排，把 accumulator 以有用 layout 写入 shared memory 或 global memory。

这让 Ampere 模型保持简单，但也把大量 layout 工作暴露给 kernel。输入侧使用 `ldmatrix` 创建 fragment。计算指令读写 register fragment。输出侧由这些 fragment 的普通 store 处理。

## Ampere 上的 Swizzle

Ampere kernel 已经需要 shared memory swizzle。原因是 shared memory tile 通常以一种访问 pattern 写入，又以另一种访问 pattern 读取。

假设一个 tile 沿行从 global memory 填充。row-major layout 会让这个写入 coalesced 且 bank friendly。但 `ldmatrix` 稍后可能以一种实际上沿列或跨 8 by 8 subtile 行走的 pattern 读取该 tile。使用普通 row-major layout 时，这些 read 可能堆叠到同一个 shared memory bank 上。

对于一个简单的 `(8, 64)` float16 tile，一行是：

```text
64 * 2 bytes = 128 bytes
```

这正好是一整条 shared memory bank line。沿固定 column 向下走时，每行前进 128 bytes，所以 bank index 重复。八行可能塌缩到同一个 bank 上，产生 8-way conflict。

改成普通 column-major layout 并不能解决整个问题。它通常只是把 conflict 移到另一个访问上。row write 会变差，而 column-style read 会变好。

XOR swizzle 通过让 physical column 依赖 row 来修复这一点。一个简单版本是：

```text
physical_col = logical_col xor row
```

逻辑 tile 保持不变。shared memory 中的物理放置被置换，使 row-style write 和 Tensor Core read pattern 都能避免 bank conflict。

在 Ampere 上，这种 swizzle 通常通过手写 shared memory index math 表达。后续代际会让它成为硬件引擎使用的 descriptor format 的一部分。

![在普通 row-major tile 上，row write 分散到多个 bank，而 column read 会在一个 bank 上冲突；XOR swizzle 在不放弃 coalesced row write 的情况下把 column read 分散到多个 bank](../img/swizzle_conflict.svg)

## Hopper：`wgmma`、Shared Memory Descriptor 和 Swizzle Format

Hopper 改变了 Tensor Core 路径的输入侧。它不再要求每个 operand 都用 `ldmatrix` 加载到寄存器中，Hopper `wgmma` 可以直接从 shared memory 读取 operand。

B operand 从 shared memory matrix descriptor 读取。A operand 可以从 shared memory descriptor 读取，也可以从寄存器读取，对应 `.ss` 和 `.rs` 形式。

这移除了 SMEM-sourced operand 的显式 `ldmatrix` 步骤。但它没有移除 layout 要求。Tensor Core 仍然期望 operand 按精确的 shared memory format 存储。区别在于，该 format 现在通过 matrix descriptor 描述给硬件。

## Hopper Tensor Core 期望什么

Hopper shared memory matrix descriptor 是对 shared memory 中 matrix tile 的紧凑描述。它告诉 `wgmma` 如何把逻辑 operand 坐标转换成 shared memory address。

descriptor 包含如下字段：

```text
start address
leading dimension offset
stride dimension offset
swizzle mode
base offset
```

具体解释取决于 operand major mode。对于 K-major tile，一个 stride 沿 K 前进，另一个沿 M 前进。对于 MN-major tile，角色会交换。

swizzle mode 是 shared memory descriptor format 之一，例如：

```text
SWIZZLE_NONE
SWIZZLE_32B
SWIZZLE_64B
SWIZZLE_128B
```

swizzle mode 决定两件事。它决定 descriptor 使用的 atom shape，也决定该 atom 内应用的 XOR permutation。例如，128-byte swizzle mode 把 operand 看成由 8-row by 128-byte atom 组成的 grid，并在每个 atom 内应用 swizzle。

kernel 仍然必须正确放置字节。TMA 通常填充 shared memory tile，而 TMA descriptor 必须使用之后 `wgmma` descriptor 所指明的同一个 swizzle format。如果 TMA 写入一个 128-byte swizzled tile，`wgmma` descriptor 就必须把它作为 128-byte swizzled tile 读取。如果 descriptor 和数据不一致，Tensor Core 会读取被打乱的 operand。

这是相较 Ampere 的主要变化。swizzle 不再只是隐藏在手写 shared memory indexing 中。Hopper 让它成为一等 descriptor format。写入 tile 的 TMA load 和读取 tile 的 `wgmma` 指令都可以指明同一种 format。

![Hopper shared memory matrix descriptor 把 operand 坐标映射到 swizzled shared memory atom：descriptor stride 选择 atom，swizzle 选择 atom 内的 byte position](../img/smem_descriptor.svg)

## Hopper 输出仍使用寄存器

Hopper 改变了输入路径，但 accumulator 仍然位于寄存器中。

一条 `wgmma` 指令把 accumulator 写入 per-thread register fragment。精确 fragment 大小和寄存器数量取决于 instruction shape，例如 `m64nNk16`，其中 N 会改变 accumulator register 数量。但基本思想与 Ampere 相同：epilogue 消耗一个 register fragment。

因此 Hopper 具有混合 layout 模型。输入 operand 可以直接来自 shared memory descriptor，swizzle 由硬件描述。输出 accumulator 仍是 register layout 问题。

Blackwell 改变的是输出侧。

## Blackwell：`tcgen05` 和 TMEM

Blackwell 保留了 data operand 的 shared memory descriptor 思路。A 和 B 仍在 shared memory 中按 Tensor Core 期望的 layout 准备。某些模式也可以从 TMEM 读取 A operand。

主要变化是 accumulator。`tcgen05.mma` 把它的 accumulator 写入 Tensor Memory，也就是 TMEM，而不是把它作为 long-lived register fragment 保留。在 compute phase 期间，accumulator 留在 TMEM 中。epilogue 稍后使用 `tcgen05.ld` 把它加载回寄存器。

这把输出 layout 问题从寄存器移到了 TMEM。kernel 必须分配 TMEM，选择正确的 TMEM layout，等待 MMA completion，然后使用匹配的 `tcgen05.ld` 路径为 epilogue 恢复 accumulator fragment。

`cta_group::1` 和 `cta_group::2` 如何把 accumulator 跨一个或两个 CTA 分割的细节会在 {ref}`chap_tensor_cores` 中介绍。与早期代际差异最大的 layout 是 block-scaled scale-factor layout。

## TMEM 中的 Scale Factor Layout

Block-scaled MMA 模式（例如 `mxfp8` 和 `nvfp4`）会增加 scale-factor operand。除了 A 和 B，MMA 还会读取：

```text
SFA(M, SFK)
SFB(N, SFK)
```

其中 `SFK` 是 K scale block 的数量。

data operand A 和 B 位于 shared memory。scale factor 位于 TMEM。这给了它们一条不同的移动路径。

TMA 从 global memory 加载到 shared memory。它不会直接加载到 TMEM。因此 scale factor 通常分两步移动：

```text
global memory to shared memory with TMA
shared memory to TMEM with tcgen05.cp
```

只有完成这次 copy 后，scale factor 才会位于 `tcgen05.mma` 期望读取的内存空间中。

TMEM scale-factor layout 使用 TMEM 硬件坐标 Lane 和 Col。在 TIRx layout 记法中，这些轴写作 `TLane` 和 `TCol`。

一个 128-row scale vector 会 compact 到一个 32-lane group 中，然后复制到 TMEM 的四个 32-lane window 上。在 layout 记法中，核心 pattern 是：

```text
S[(32, sf_per_mma) : (1@TLane, 1@TCol)] + R[4 : 32@TLane]
```

shard 放置基础的 32-row group：

```text
TLane = r
TCol  = s
```

replica 项会在 lane offset 0、32、64 和 96 处添加副本：

```text
TLane = r + 32 * q, where q in {0, 1, 2, 3}
TCol  = s
```

这就是 `warpx4` broadcast pattern。同一个紧凑 scale-factor group 在完整的 128-lane TMEM 空间中变得可见。

32-bit `TCol` cell 内还有字节 packing。packing 取决于 `scale_vec` mode：

```text
1X: one scale value is broadcast across the 32-bit cell
2X: two scale values are packed, each duplicated
4X: four K-block scale values are packed
```

![scale_vec 字节 packing：1X 把一个 scale broadcast 到 4-byte cell；2X pack 两个 scale，且各自 duplicated；4X pack 四个 K-block scale](../img/sf_scale_vec.svg)

这种 packing 在 Ampere 或 Hopper 中没有直接对应物，因为这些代际没有用于 `tcgen05` block-scaled MMA 的 TMEM scale-factor operand。

在 `cta_group::2` 中，scale factor 会跟随它所缩放的数据。SFA 缩放 A，因此它按 M 在两个 CTA 之间 split，匹配每个 CTA 拥有的 A row。SFB 缩放 B，而 B 由计算的两个 CTA half 共享，因此 SFB 会 multicast 到两个 CTA（{ref}`chap_tensor_cores`）。

## 一个反复出现的 Fragment

虽然周围的内存路径会变化，但有一个结构不断返回：m8n8 风格的 register fragment。

在 Ampere 上，`ldmatrix` 构建这个 fragment，使 `mma.sync` 可以读取它。

在 Hopper 上，`wgmma` 把 accumulator 作为 register fragment 写出，供 epilogue 使用。

在 Blackwell 上，accumulator 在 compute 期间位于 TMEM，但 `tcgen05.ld` 会在 epilogue 处理和存储它之前，把它加载回 register fragment（{ref}`chap_tmem`）。

所以 fragment 并没有消失。它的角色改变了。早期代际在整个 compute phase 都把 accumulator 保存在那里。Blackwell 主要在 TMEM 和 epilogue 之间的边界使用它。

## 主线

在 Ampere 上，kernel 显式构建 Tensor Core register fragment。Shared memory swizzle 大多通过 index math 由 kernel 负责。

在 Hopper 上，Tensor Core 可以通过 matrix descriptor 直接从 shared memory 读取 operand。Swizzle 成为 TMA 和 `wgmma` 共享的命名 descriptor format。

在 Blackwell 上，输入侧仍使用 shared memory operand，但 accumulator 移到 TMEM。Block-scaled MMA 还增加了必须 stage 到 TMEM 中的 scale-factor operand。

descriptor 并没有消除 layout 工作。它们只是让 contract 显式化。kernel 仍然必须确保数据移动路径、内存 layout 和 Tensor Core 指令都一致。写入 swizzled SMEM tile 的 TMA descriptor、读取该 tile 的 MMA descriptor，以及附着在 buffer 上的 layout，都必须描述同一种物理排列。

如果这些部分中有任何一个不一致，硬件仍会运行。它只是会读错字节，或者以很慢的方式读取。这就是为什么 layout 不是 Tensor Core kernel 周围的装饰。它是指令接口的一部分。
