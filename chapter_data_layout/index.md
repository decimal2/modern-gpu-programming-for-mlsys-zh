(chap_data_layout)=
# 数据布局及其记法

:::{admonition} 概览
:class: overview

- *数据布局（data layout）* 把张量的逻辑索引映射到物理位置，并决定 coalescing、bank conflict，以及某个引擎能否读取一个 tile。
- 本书用一种记法书写 layout：`S[(shape) : (strides)]`，其中包含命名轴（`@laneid`、`@TLane` 等），并用 replication 项 `R[...]` 表示 broadcast 或复制的数据。
- Swizzle 是一种地址的 XOR 重映射，用于消除 shared-memory bank conflict。
:::

同一组数字，如果以不同物理排列写入内存，在同一块 GPU 上的运行速度可能相差一个数量级。

原因是张量的逻辑索引并不说明它的字节实际位于哪里。硬件对这种放置方式高度敏感：它决定 32 个 lane 的 load 是合并成一次 transaction，还是散成 32 次；决定它们的地址会落在不同 memory bank，还是冲突并被串行化；甚至决定一个 tile 是否匹配 Tensor Core 能读取的字节排列。

机器学习程序通常用逻辑 shape 描述张量。**数据布局（data layout）** 补上缺失的物理部分：它说明具有逻辑索引 `(i, j, …)` 的元素位于何处，无论是在内存、寄存器，还是某种其他硬件存储中。

本章介绍现代 GPU 编程中出现的主要 layout。为了让讨论可控，我们发展一种紧凑的 **记法（notation）**，用它描述机器学习系统会遇到的多种情况。最后我们讨论 **swizzling**，也就是让对同一个 tile 的按行和按列访问同时高效的机制。

## Shape–Stride 模型

在进入 GPU 专用 layout 之前，值得从最简单的 layout 开始，因为本章其余内容都建立在它之上。从根本上说，一个 layout 只有两部分：一个 **shape** 和一组匹配的 **strides**。我们把这一对写作 `S[(shape) : (strides)]`；要找到一个逻辑索引所在的位置，只需把该索引与 strides 做点积。例如，一个 row-major 4×4 矩阵如下：

```text
S[(4, 4) : (4, 1)]        addr(i, j) = i·4 + j·1
```

这不过是经典的 shape/stride 模型，用紧凑方式写出（是 CuTe 记法的 row-major 简化版），后续一切都建立在它之上。

事实上，你几乎肯定已经用过这个模型。任何写过 PyTorch 或 NumPy 的人都用过，因为这些库中的张量*正是*一个 shape 加上一组基于扁平 storage buffer 的 stride：

```python
import torch
t = torch.arange(12).reshape(3, 4)
t.shape        # torch.Size([3, 4])
t.stride()     # (4, 1)        ← exactly S[(3, 4) : (4, 1)]
```

一旦你这样看待张量，就会明白为什么许多 “reshape” 操作根本不会触碰数据。它们只是重写 strides，并返回同一 storage 上的一个 **view**；最清楚的例子是 transpose 或 permute：

```python
tt = t.permute(1, 0)               # or t.T
tt.shape                           # torch.Size([4, 3])
tt.stride()                        # (1, 4)        ← strides swapped, no data moved
tt.data_ptr() == t.data_ptr()      # True, same bytes
```

这里 `t.permute(1, 0)` 是在*同一块*内存上的 `S[(4, 3) : (1, 4)]`：transpose 纯粹是 stride 的变化，没有移动任何一个字节。对 contiguous tensor 做 `reshape` 或 `view` 时也是同样故事：旧 storage 之上的新 shape 和新 strides。（NumPy 行为相同；唯一差别是它的 `.strides` 以字节而不是元素计数。）

这正是 layout 在 GPU 上的工作方式，本章剩余部分实际上都是同一个思想的一系列变体：一个 tile 的映射（无论映射到内存，还是通过稍后引入的命名轴映射到 lane 和寄存器）是在固定 buffer 上的一条 stride 规则，因此重排一个 tile 通常是改变 *layout*，而不是复制。尽管如此，我们应当谨慎看待这种推理的边界。zero-copy 的故事对单个线性地址空间上的逻辑 view 很干净；在 GPU 上，它只有在新 view 与现有字节排列和所有权安排兼容时才适用。一旦你改变哪个 thread 或寄存器拥有某个元素，或改变 SMEM swizzle，通常就需要真实的数据移动：load、store、shuffle、`ldmatrix`、transpose。

## Tile Layout

到目前为止，我们描述的是整个张量的 layout。然而，GPU kernel 很少一次性操作整个矩阵；它们处理更小的 tile，这些 tile 会由硬件的不同部分加载、变换和计算。好消息是，tiling 不需要新概念。它仍然只是一个 layout，只是现在多写几个维度。把一个 8×8 矩阵切成 2×4 tile，我们得到一个 4-D layout，其坐标为 `(tile_row, row_in_tile, tile_col, col_in_tile)`，strides 的选择使每个 tile 保持连续：

```text
S[(4, 2, 2, 4) : (16, 4, 8, 1)]
```

逻辑 `(i, j)` 先变成 `(i//2, i%2, j//4, j%4)`，再经过 strides。值得注意的是，这个记法表达 tiling 时完全不需要任何特殊的 “tile” 概念：它仍是前面的 shape–stride 模型，只是把索引拆成 outer 和 inner 坐标。

下面的交互式可视化展示了一个逻辑矩阵索引如何被分解为 tile 坐标，然后映射到物理地址。

```{raw} html
<iframe src="../demo/tiled_layout.html" title="Tile layout: interactive address computation" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：点击一个单元格，查看它的 tiled index 和 address。*

## 命名轴

到目前为止，`S[...]` 中的每个 stride 都表示线性内存中的一个 offset，我们也把 address 当作那里的一处位置。但在 GPU 上，数据可以位于不止一种地方：除了内存，一个 tile 还可能分布在 warp lane、thread register，或 TMEM lane 和 column 之中。为了统一描述这些情况，我们用 **命名轴（named axes）** 扩展记法。思路是让每个 stride 系数携带一个 axis tag，说明它沿哪个空间移动：`@m` 表示普通内存，`@laneid` 表示 warp lane，`@reg` 表示寄存器，`@warpid` 表示 warp，`@TLane` / `@TCol` 表示 TMEM 坐标。有了这些 tag，一个 layout 就不仅能描述数据在内存中的位置，还能描述它如何分布到操作它的硬件资源上。

一旦显式写出内存 tag，内存中一个 row-major 8×16 tile 就只是：

```text
S[(8, 16) : (16@m, 1@m)]
```

当 layout 描述的是数据*跨 thread 分布*，而不是铺在线性内存中时，这些 tag 就开始发挥作用。以 `S[(8, 4, 2) : (4@laneid, 1@laneid, 1@reg)]` 为例：它不是指向线性内存，而是把行和列映射到 lane ID 以及每个 lane 的寄存器。这里的 `laneid` 表示 warp 内的 warp lane index，即 `thread_index % warp_size`。这正是你会在 {ref}`chap_layout_generations` 中看到的 tensor-core register fragment。

下面的交互式可视化展示了一个 layout 如何把张量元素分布到 warp lane 和每个 lane 的寄存器上，而不是放在线性内存中。

```{raw} html
<iframe src="../demo/thread_register.html" title="Thread + register layout via named axes" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：一个基于 `@laneid` 和 `@reg` 的 layout；点击一个单元格，查看哪个 lane/register 持有它。*

## Distributed Layout

命名轴之所以有用，是因为它们让我们能统一描述系统许多层级上的放置方式，包括*跨整个设备*的放置。我们刚刚用它们描述了单个 GPU 内的 lane 和寄存器，但同样思想可以向外延伸：`@gpuid_x` 和 `@gpuid_y` 等轴可以表示数据位于 GPU mesh 中的何处，有了它们，这种记法就能捕获分布式训练和推理中出现的 sharding pattern。轴还没有捕获的一件事是 *replication*，也就是数据被复制到多个位置。因此我们加入记法 `R[n : stride]`，其中 `R` 标记 replicated dimension。例如，`R[2 : 1@gpuid_x]` 描述沿 `@gpuid_x` 轴的 replication。把两者放在一起，一个表达式就能同时把张量 shard 到 2×2 GPU mesh 上，并沿一个轴复制：

```text
S[(2, 4, 8) : (1@gpuid_y, 8@m, 1@m)] + R[2 : 1@gpuid_x]
```

下面的 demo 在一个小 GPU mesh 上展示了这种 partition-and-replication 组合模式。点击任意单元格可以查看哪个设备持有它，并观察 `@gpuid_x` replication 如何在配对设备上放置相同副本；按钮可以在 fully-sharded、shard + replica 和 shard + offset layout 之间切换。

```{raw} html
<iframe src="../demo/tile_distributed.html" title="Distributed layout across a GPU mesh" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：一个分布在 2×2 GPU mesh 上的 layout；点击一个单元格，查看哪个设备持有它。*

### Kernel 内 Replication Pattern：TMEM 中的 Scale Factor

我们刚刚为 GPU mesh 引入的 replication dimension `R[...]` 并不只和多设备有关。同一个构造也可以描述完全发生在单个 kernel 内部的事情：硬件*跨 lane broadcast* 的数据。Blackwell 的 block-scaled MMA（{ref}`chap_layout_generations`）就是一个好例子。它的 scale factor 位于 TMEM 中，其中一个 128 行 scale vector 只存储在 **32 个 TMEM lane** 中，逻辑行 `r` 进入 TMEM lane `r % 32`，而 `r // 32` 沿 column 方向展开。这 32 个已存储的 TMEM lane 随后会**沿 TMEM `TLane` 轴被复制**，从 32 个扩展到 128 个 TMEM lane，使 reading warpgroup 的四个 warp 各自在自己的 32-lane TMEM window 中找到一份副本。这是 `warpx4` broadcast，我们用 replication dimension 来书写它。读取本身由这些 warp 的 thread 执行：

```text
S[(32, …) : (1@TLane, …)] + R[4 : 32@TLane]
```

这会以 32 个 TMEM lane 为 stride 产生四个 replica：TMEM lane `l`、`l+32`、`l+64` 和 `l+96` 都持有同一个 scale。和前面一样，replication dimension 不携带新数据；它只是说明“同一个值位于四个 TMEM-lane 位置”，就像刚才 `@gpuid_x` 把一行 broadcast 到 GPU mesh 中一样。

下面的交互式 demo 同时展示两个步骤：紧凑 packing 到 32 个 TMEM lane，然后通过 `warpx4` broadcast 扩展到 128 个 reading lane。

```{raw} html
<iframe src="../demo/sf_tmem.html" title="Scale factors in TMEM: packing and warpx4 replication" loading="lazy"
        style="width:100%; min-width:1040px; height:560px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：点击一个 scale factor `SFA[m, sf]`；它会在 lane `m mod 32`、column `(m // 32)·4 + sf` 处 pack 进 TMEM，然后沿 `TLane` 轴 `warpx4` broadcast 到四个 lane copy（`l`、`l+32`、`l+64`、`l+96`），每个 warp 的 32-lane window 各有一份。*

每个 column 内的字节 packing（`scale_vec` 1X/2X/4X 模式）和 `cta_group::2` split 会在 {ref}`chap_layout_generations` 中介绍。

已经熟悉 CuTe 的读者，可以把本章记法看作它的 row-major 变体，并扩展了显式的硬件命名轴和专用 replication 结构。

## Swizzle Layout

本章的最后一种 layout 是为了解决一个具体硬件问题。GPU 上的 shared memory 被组织成 memory bank，不同 lane 落在不同 bank 上时访问最快。当多个 lane 转而访问*同一个* bank 内的不同地址时，硬件只能把它们串行化，我们就会付出 **bank conflict** 的代价。

在张量程序中，这很难避免，因为内存访问不是纯线性顺序。处理矩阵时，我们经常需要读取同一个 tile 的 row slice 和 column slice，这造成了真正的张力：对按行访问高效的 layout 往往会让按列访问产生 bank conflict，而偏向列的 layout 又会伤害按行访问。**Swizzling** 就是为打破这种张力而设计的技术。

swizzle 背后的思路是对地址映射做置换，通常是让 column index 与 row 做 XOR，使得*行访问和列访问*最终都分散到不同 bank 上。它提供的 conflict-free 保证是有条件的：只对匹配的元素宽度、swizzle mode 和访问模式（也就是某个引擎 descriptor 所期望的模式）成立，而不对任意元素宽度或对齐方式成立。

下面第一个交互式 demo 让这一点更具体。点击一个 column index，观察每个元素落在哪个 bank：左侧的普通 row-major tile 中，一个 column 会把全部八个元素汇入同一个 bank，因此 read 被串行化为八个 cycle；右侧的 XOR-swizzled layout 中，同一 column 被分散到八个不同 bank，因此一个 cycle 就能读完。

```{raw} html
<iframe src="../demo/swizzle_8x8.html" title="8x8 XOR swizzle" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：一个 8×8 tile，在普通 row-major 中按列访问会产生 bank conflict；XOR swizzle 后无冲突。*

这个小的 8×8 示例捕捉了核心思想，但真实 GPU 内存的 bank 数远多于这个玩具图。为了让 swizzling 在完整规模上工作，我们不会把整个 tile 当作一个整体对象处理。相反，我们把内存切成小 segment，并在每个 segment 内应用 swizzle pattern。实践中最常见的情况是 `SWIZZLE_128B`，围绕 128-byte segment 组织，这样同一个 row/column remapping 技巧就能自然适配 32-bank memory system。

下面的交互式 demo 展示了一个具体硬件 swizzle：`SWIZZLE_128B`，这样在跨格式泛化之前，可以先看到逐 segment 重复的 pattern。

```{raw} html
<iframe src="../demo/swizzle_128B.html" title="SWIZZLE_128B layout" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：128-byte segment 内的 `SWIZZLE_128B` pattern；逐步查看 read cycle，观察 `physical_sector = logical_sector XOR row` 如何把每个 column 分散到不同 bank。*

同样思想可以扩展到这个 128-byte 情况之外。为了简化可视化，我们现在用单个色块表示一个 segment，而不是绘制每个 bank。一般来说，硬件会定义一个小的重复 **atom**，置换就应用在这个 atom 上，而不同 swizzle mode 会选择不同 atom 大小。`SWIZZLE_128B` 使用 8 × 128 B atom，`SWIZZLE_64B` 使用 8 × 64 B atom，`SWIZZLE_32B` 使用 8 × 32 B atom；整个 tile 再由正在使用的 atom 平铺而成。

最后一个交互式 demo 允许你在这些格式之间切换（包括一个 16 B interleaved mode），选择数据类型，并 hover 任意单元格直接检查一个 atom 内部的元素排列。这正是推理某条 load/store 指令期望哪种 swizzle 时所需的细节层级。

```{raw} html
<iframe src="../demo/swizzle_atom_general.html" title="Swizzle atom layout per format (128B/64B/32B)" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：选择一种 swizzle format（以及 data type）查看它的 atom shape（8 × N B）；hover 一个单元格，查看其中元素如何被置换。*

应该选择哪种模式？经验法则是优先选择 tile 能填满的*最大* atom。一个 N-byte atom 要求 tile 的 contiguous dimension 至少有 N bytes，并且是它的倍数，因此 `SWIZZLE_128B` 只在一行至少跨 128 bytes，或 64 个 `float16` 元素时适用。当它能适配时，它是默认选择，因为它的 8 × 128 B atom 覆盖一整条 128-byte bank line，因此能一次把一个 column 分散到全部 32 个 bank，在 fp16 中为 8 行和 8 列提供 conflict-free access。但当问题 shape 迫使 contiguous dimension 较小时，tile 就无法填满 128 B atom，你需要降到 `SWIZZLE_64B` 或 `SWIZZLE_32B`，也就是该 row 仍能覆盖的最大 atom。

你永远不需要手算这些置换后的地址，而且值得精确说明 swizzle 与 `S[...]` 记法的关系：它*不是*该 affine map 的一部分。它是叠加在其上的一个独立、非仿射层。`S[...]` layout 把元素放在线性内存（`@m`）地址上，随后 swizzle 对该地址进行置换；在 TIRx layout API 中写作 `ComposeLayout(swizzle, tile)`（{ref}`chap_tirx_layout_api`）。你的任务只是为每个接触该 tile 的 op 选择一致的模式，然后让 composed layout 处理剩余工作。

这个相同的 composed layout 也是硬件填充的内容，这正是 swizzling 和 tiling 汇合的地方。TMA descriptor 是多维的，因此一个三维 box 可以同时描述 tile 的 atom tiling，以及每个 atom 内的 swizzle；一次 TMA load 就会按 atom 逐个布局 tile，并在写 shared memory 时对其 swizzle（{ref}`chap_tma`），不需要单独的 swizzling pass。*哪一种* swizzle 是每个引擎所要求的，则取决于 GPU generation，这也是下一章的主题。
