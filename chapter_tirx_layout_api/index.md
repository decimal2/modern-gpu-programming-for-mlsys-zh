(chap_tirx_layout_api)=
# TIRx Layout API

:::{admonition} 概览
:class: overview

- TIRx layout API 把 {ref}`chap_data_layout` 中的 layout 记法转换为编译器对象。主要对象是 `TileLayout`、`SwizzleLayout` 和 `ComposeLayout`。
- `TileLayout` 描述命名硬件轴上的仿射放置。它由 shard spec `S[...]`、replica spec `R[...]` 和可选 offset 构造。
- layout 会把一个逻辑坐标映射到一个或多个物理坐标。`layout.apply()` 会求值这个映射。
- `SwizzleLayout` 描述用于避免 bank conflict 的 XOR-based shared-memory swizzle。`ComposeLayout` 会把 swizzle 叠在 tile layout 之上。
- `tmem_datapath_layout`、`tcgen05_atom_layout` 和 `wg_local_layout` 等现成构造器覆盖了 kernel 中反复出现的硬件 layout。
:::

{ref}`chap_data_layout` 介绍了本书通用的记法：tile shape、命名轴上的一组 stride，
以及一个可选的 replication 项，用于描述被复制而不是被分区的值。本章会把这种记法
转换为编译器使用的 API。

目标是让页面上的记法和 kernel 中的代码看起来几乎一样。当你写下这样的 layout：

```python
S[(128, 256) : (1@TLane, 1@TCol)]
```

你并不只是在写解释，而是在构造一个可以附加到 buffer 上的 `TileLayout` 对象。之后，
每个触碰该 buffer 的 tile operation 都可以从 layout 中读取它的放置方式。placement
只写一次、检查一次，然后由编译器复用。

layout 可以在从 pool 分配时附加，也可以在声明 buffer 时附加：

```python
pool.alloc(shape, dtype, layout=layout)

T.decl_buffer(shape, dtype, scope=scope, layout=layout)
```

从那时起，buffer 就携带了自己的物理放置。tile operation 不需要重复说明每个元素位于何处。

layout 对象位于同一个 module：

```python
from tvm.tirx.layout import (
    TileLayout,
    SwizzleLayout,
    ComposeLayout,
    S,
    R,
    laneid,
    warpid,
    tid_in_wg,
    TLane,
    TCol,
    m,
    tcgen05_atom_layout,
    tmem_datapath_layout,
)
```

这个 API 背后有一个核心思想：layout 不一定把一个逻辑索引映射到单个物理地址。它会把
一个逻辑索引映射到命名轴上的一组物理坐标。通常情况下，这个集合只有一个元素；当存在
replication 时，同一个逻辑元素会有多个物理放置。

这就是 layout 模型包含三部分的原因：shard、replica 和 offset。shard 放置元素，
replica 把它复制到额外坐标，offset 平移整个 placement。

## 通过例子理解 layout

下面的例子展示 API 的基本形状。

TMEM 中的 accumulator 可以写成 TMEM 轴上的直接 placement：

```python
acc = TileLayout(S[(128, 256) : (1@TLane, 1@TCol)])
```

这里逻辑行映射到 `TLane`，逻辑列映射到 `TCol`。在 {ref}`chap_tmem` 中，这些硬件坐标
称为 Lane 和 Col。在 TIRx layout 记法中，这些硬件轴写作 `TLane` 和 `TCol`。

block-scaled MMA 的 scale-factor layout 使用 replication：

```python
scale_factor_layout = TileLayout(
    S[(32, sf_per_mma) : (1@TLane, 1@TCol)] + R[4 : 32@TLane]
)
```

shard 在 TMEM 中放置一个 32 行 group。replica 以 32 lane 的 stride 把该 group
重复四次，因此这个 32 行 group 在完整 128-lane TMEM 空间中都可见。

Tensor Core register fragment 可以分布到 lane 和 warp 上：

```python
frag = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
)
```

同一个物理轴可以出现多次。在这个例子中，两个不同 iter 都会贡献到 `laneid`。没有显式轴的
stride 会使用默认 memory axis `m`。

在真实 kernel 中，常见硬件 layout 通常来自构造器：

```python
acc = tmem_datapath_layout("D", 128, 256)

ld = tcgen05_atom_layout("32x32b", (128, 64), "float32")
```

这些构造器返回普通 `TileLayout` 对象。它们只是便利函数，不是另一套机制。你可以检查返回的
layout、把它与其他 layout 组合，或者在 shape 不常见时手写底层的 `S[...]` 和 `R[...]` 形式。

## 交互式 Demo

在讲机制之前，先有一个具体对象可以操作会很有帮助。下面的 demo 允许你选择 preset
layout、编辑 logical shape 和 `S` 或 `R` 项、选择 dtype 和 swizzle mode，并点击一个元素
查看哪个或哪些物理坐标拥有它。

```{raw} html
<p>
  <a class="reference external" href="../_static/tirx-layout-demo/index.html"
     target="_blank" rel="noopener"
     style="display:inline-block; padding:10px 18px; background:#3b82f6;
     color:#fff !important; font-weight:700; border-radius:8px;
     text-decoration:none;">▶ 全屏打开 demo ↗</a>
</p>
<iframe id="tirx-layout-demo-frame" src="../_static/tirx-layout-demo/index.html?notitle"
        style="width:100%; height:1040px; border:1px solid #dfe1e6;
        border-radius:10px; margin:10px 0 6px; display:block;"
        title="TIRx interactive layout demo" loading="lazy"></iframe>
<script>
// The demo (viz-base.js) posts its content height; size the iframe to fit so
// there is no inner scrollbar. This demo is responsive (fills the width), so
// only the height follows content.
(function () {
  var f = document.getElementById('tirx-layout-demo-frame');
  window.addEventListener('message', function (e) {
    var d = e.data;
    if (!d || d.type !== 'demoHeight' || !d.height) return;
    if (f && e.source === f.contentWindow) f.style.height = d.height + 'px';
  });
})();
</script>
```

这个 demo 很有用，因为 API 的大部分内容只是 demo 所展示过程的精确定义。一个逻辑元素进入
layout。layout 会 flatten 它，把它拆分到各个 iter 上，在命名轴上累加坐标，然后在需要时
应用 replication。

## TileLayout

`TileLayout` 是主要的 affine layout 对象。它通常使用和正文相同的记法书写：

```python
TileLayout(S[shape : strides])
```

`S` 项是 shard spec。你可以把它读作：取一个这种 shape 的逻辑 tile，并用这些命名轴上的
stride 放置它。

当一个值需要出现在多个位置时，shard spec 会用 replica spec 扩展：

```python
TileLayout(S[shape : strides] + R[replica_shape : replica_stride])
```

也可以添加可选 offset：

```python
TileLayout(S[shape : strides] + R[replica_shape : replica_stride] + offset)
```

在表层之下，这些部分由 iter 表示。iter 是一个三元组：

```text
(extent, stride, axis)
```

它描述命名轴上的一次 strided walk。extent 表示该 iter 有多少个位置。stride 表示每一步移动多远。
axis 表示被改变的是哪个硬件坐标。

layout 有三个部分。

### Shard

shard，或 `D`，是由 `S[...]` 构造的部分。它把逻辑索引分区到一个或多个 iter 上，并产生
base physical coordinate。

For example:

```python
S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
```

有四个 shard iter。它们的 extent 分别是 `8`、`2`、`4` 和 `2`。它们的 stride 把数据放在
`laneid`、`warpid`、再次放在 `laneid`，以及默认 memory axis `m` 上。

这推广了普通的 shape-and-stride 规则。区别在于，stride 附加到命名硬件轴上，而不是附加到单个
flat address 上。

### Replica

replica，或 `R`，描述同一个逻辑元素的额外物理副本。replica iter 独立于逻辑索引。它们枚举
hardware space 中的额外 offset。

For example:

```python
R[2 : 4@warpid]
```

会在 `warpid` 轴上创建两个相隔四个 warp 的副本。

replication 不是为了方便而设计的小技巧。它描述真实硬件行为。有些数据会在 warp、lane 或内存区域之间
broadcast。logical-to-physical mapping 很自然地支持这一点，因为一个逻辑元素可以映射到一组物理坐标。

### Offset

offset，或 `O`，是加到每个结果上的固定坐标。

For example:

```python
5@warpid
```

会在 `warpid` 轴上把整个 placement 平移 5。

offset 用于把 tile 放在选定的 base coordinate 上、为独占使用保留区域，或描述同一资源中从另一个 tile
之后开始的 tile。

### 组合各个部分

layout 会按顺序应用这三个部分。

首先，shard 计算 base coordinate。然后，replica 把这个坐标扇出为零个或多个额外副本。最后，
offset 平移每个坐标。

对于逻辑坐标 `x`，结果是：

```text
L(x) = { D(x) + r + O | r in R }
```

如果没有 replica，`R` 只包含零 offset，因此结果是单元素集合。如果有 replica，结果会为每个
replica 位置包含一个坐标。

在 TIRx 语法中，一个完整 layout 可以写成这样：

```python
layout = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
    + R[2 : 4@warpid]
    + 5@warpid
)
```

从左到右读，shard 放置逻辑 tile；replica 在相隔四个 warp ID 的位置创建第二份副本；offset
把整个 placement 平移到从 `warpid = 5` 开始。

如果 iter 已经构造为对象，同一个 layout 可以直接构造：

```python
TileLayout.from_iters(shard, replica, offset)
```

多数用户代码会使用 `S[...]` 和 `R[...]` 记法，因为它更接近数学形式。

## 命名轴

layout 中的轴不是匿名维度。每个轴都命名一个真实硬件坐标或 compiler-level placement coordinate。

Examples include:

```text
bx, by, bz
cbx, cby, cbz
tx
warpid
laneid
wgid
tid_in_wg
wid_in_wg
m
P, F
Bank
TLane, TCol
```

`bx`、`by` 和 `bz` 等 grid axis 把工作放置到 CTA 之间。`cbx`、`cby` 和 `cbz`
等 cluster axis 把工作放置到 CTA cluster 内部。`tx`、`warpid`、`laneid`、
`tid_in_wg` 和 `wid_in_wg` 等 thread axis 描述 CTA 或 warpgroup 内部的所有权。
轴 `m` 是默认 linear memory axis。`P` 和 `F` 用于二维 scratchpad-style placement。
`Bank` 命名 shared memory bank。`TLane` 和 `TCol` 是 TMEM Lane 和 Col 坐标在
TIRx layout 中的名称。

轴名是 layout 的一部分。这很重要，因为两个整数值相同的坐标可以表示不同的硬件事物。
`1@tx` 不等于 `1@tid_in_wg`。`1@laneid` 不等于 `1@TLane`。layout 会让这些含义保持显式。

## 正向映射

求值 layout 的意思是取一个逻辑坐标，并计算它在物理上落到哪里。对应 API 方法是：

```python
layout.apply(*coord)
```

对没有 replication 的 layout，结果是一个坐标字典。有 replication 时，结果是一组坐标字典。
坐标字典把轴名映射到整数位置，例如：

```python
{"laneid": 7, "warpid": 2, "m": 1}
```

求值规则有四步。

第一步，以 row-major 顺序 flatten 逻辑坐标。对于逻辑坐标：

```text
x = (x0, x1, ..., xr-1)
```

位于逻辑 shape：

```text
(S0, S1, ..., Sr-1)
```

中的 flat index 是：

```text
flat = x0 * S1 * S2 * ... * Sr-1
     + x1 * S2 * ... * Sr-1
     + ...
     + xr-2 * Sr-1
     + xr-1
```

第二步，把该 flat index 按 shard extent 拆分。如果 shard extent 是：

```text
(e0, e1, ..., en-1)
```

则拆分会产生分量：

```text
c0, c1, ..., cn-1
```

使用 shard extent 上相同的 row-major 顺序。

第三步，使用每个分量的 stride 把它累加到对应轴上。如果 shard iter `k` 的 extent 为
`ek`、stride 为 `sk`、axis 为 `ak`，那么分量 `ck` 贡献：

```text
ck * sk @ ak
```

同一轴上的所有贡献会相加。然后加上 offset。

第四步，应用 replica iter。每个 replica iter 会贡献一个独立于逻辑坐标的额外 offset。
如果有多个 replica iter，layout 会枚举所有组合。

这个规则的一个有用结果是，layout 不需要 hard-code 输入 shape。它需要的是逻辑 tile 的元素总数
等于 shard extent 的乘积。只要满足这一点，flatten 和 split 就定义了映射。

## 案例：Tensor Core Register Tile

考虑一个逻辑 `(8, 16)` tile，它分布在两个 warp 上，每个 warp 有 32 个 lane。每个 lane
拥有一个小 register fragment。register slot 由默认 memory axis `m` 表示。

```python
layout = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
    + R[2 : 4@warpid]
    + 5@warpid
)
```

从 `(8, 16)` tile 中取一个逻辑元素 `(i, j)`。

row-major flat index 是：

```text
flat = 16 * i + j
```

按 shard extent `(8, 2, 4, 2)` 拆分得到：

```text
c0 = i
c1 = floor(j / 8)
c2 = floor(j / 2) mod 4
c3 = j mod 2
```

shard 贡献为：

```text
laneid = 4 * c0 + c2
warpid = c1
m      = c3
```

加上 offset `5@warpid` 后，变为：

```text
laneid = 4 * i + floor(j / 2) mod 4
warpid = floor(j / 8) + 5
m      = j mod 2
```

replica 项：

```python
R[2 : 4@warpid]
```

会向 `warpid` 加上 `0` 或 `4`。因此完整映射是：

```text
laneid = 4 * i + floor(j / 2) mod 4
warpid = floor(j / 8) + 5 + 4 * r, where r in {0, 1}
m      = j mod 2
```

shard 把 tile 放在 warp 5 和 6 上。replica 随后把它复制到 warp 9 和 10。因此同一个逻辑元素
会出现在两个 warp 位置。

这个例子展示了为什么模型使用一组物理坐标。replication 很难自然表示为从物理坐标到逻辑坐标的函数。
它更自然地表示为从一个逻辑坐标到多个物理坐标的函数。

## 案例：Blackwell Tensor Memory

同一个 layout 模型也适用于 memory placement。轴不一定是 thread axis，也可以是 memory axis。

TMEM 由硬件 Lane 和 Col 坐标寻址。在 TIRx layout 记法中，这些轴写作 `TLane` 和 `TCol`。

考虑这个 layout：

```python
layout = TileLayout(
    S[(2, 128, 112) : (112@TCol, 1@TLane, 1@TCol)]
)
```

如果逻辑 tile shape 是 `(2, 128, 112)`，拆分分量就是逻辑坐标本身。对元素
`(a, l, c)`，映射为：

```text
TLane = l
TCol  = 112 * a + c
```

stride 为 `1@TLane` 的 extent-128 iter 填满 128 条 TMEM Lane 行。stride 为
`112@TCol` 的 extent-2 iter 和 stride 为 `1@TCol` 的 extent-112 iter 合起来覆盖
224 列：

```text
TCol in [0, 224)
```

224 列跨度是有意的。TMEM layout 不必是 2 的幂。block-scaled FP8 GEMM 可能选择
224-column accumulator，因为完整 256-column tile 会让 TMEM 容量不足以同时容纳两个
accumulator stage 加上 scale factor。layout API 可以直接表达这种 shape。

## Scale Factor Layout

上面的 accumulator layout 是纯 placement。每个逻辑 accumulator 元素映射到一个 TMEM 坐标。
block-scaled MMA 的 scale factor 不同，因为同一个物理 group 可能需要在多个 warp window 中可见。
这正是 replication 发挥作用的地方。

一个紧凑的 scale-factor layout 可以写成：

```python
scale = TileLayout(
    S[(32, sf_per_mma) : (1@TLane, 1@TCol)]
    + R[4 : 32@TLane]
)
```

shard 在 TMEM 中放置一个 32 行 scale-factor group：

```text
TLane = r
TCol  = s
```

对应逻辑 scale 坐标 `(r, s)`。

replica 项会创建四个相隔 32 lane 的副本：

```text
TLane = r + 32 * q, where q in {0, 1, 2, 3}
TCol  = s
```

因此这个 32 行 group 在 TMEM lane 0 到 31、32 到 63、64 到 95，以及 96 到 127
都可见。这就是 `warpx4` broadcast pattern（{ref}`chap_layout_generations`）。四个
warp-sized TMEM lane window 中的每一个都会看到同一个 scale-factor group。

在完整 block-scaled MMA layout 中，这个 atom 会与 M 行和 K scale-factor group 上的外层
iter 组合。根据 scale-factor dtype，多个 scale factor 也可以打包进一个 32-bit `TCol`
cell。例如，fp8 scale factor 可以把四个值打包进一个 32-bit column cell。可选的
stride-zero reuse 和 pipeline-depth iter 随后可以描述多个 MMA 之间的 scale reuse 和
double buffering。

关键在于同一个 `TileLayout` 模型可以描述两种情况。accumulator 是 TMEM 中的单一 placement。
scale factor 是同一 TMEM address space 中的 replicated placement。

## 现成 layout

多数 kernel 不会手写每个硬件 layout。TIRx 为经常出现的 layout 提供构造器。

```python
tmem_datapath_layout(datapath, rows, cols)
```

返回由 `tcgen05.mma` 写入的 TMEM accumulator layout。`datapath` 参数选择 row
placement pattern。例如，`"D"` 对应 `M = 128` 的 identity-style placement，
而 `"F"` 对应 `M = 64` 的 scattered placement。

```python
tcgen05_atom_layout(instr_shape, tensor_shape, dtype)
```

返回由 `tcgen05.ld` 或 `tcgen05.st` atom 搬运的 register tile layout。instruction
shape 的例子包括 `.32x32b`、`.16x64b`、`.16x128b` 以及相关形式。在 DSL 层面，
这是一个 warpgroup-distributed tile。lowering 期间，它会变成四条 warp-collective
`tcgen05.ld` 或 `tcgen05.st` 指令，每个 warp 一条，每个 warp 处理自己的 32 条 TMEM lane。

```python
wg_local_layout(cols, rows=128)
```

返回一个 warpgroup-local register tile，通常在 `tid_in_wg` 上每个线程一行。

这些 helper 用于避免手写常见硬件映射。它们并不隐藏模型。每个 helper 都返回一个普通
`TileLayout`，由上面描述的同一组 `S` 和 `R` 部分构成。

## SwizzleLayout 与 ComposeLayout

`TileLayout` 是 affine 的。它可以表达命名轴上的 stride、replication 和 offset。对很多
placement 来说这已经足够，包括 thread fragment、TMEM tile 和紧凑 scale-factor layout。

shared memory swizzle 需要其他东西。用于避免 bank conflict 的 swizzle 不是 affine stride
pattern，而是 linear shared-memory address 上的 XOR-based permutation。

因此 TIRx 把 swizzling 保持为单独的 layout 对象：

```python
SwizzleLayout(...)
```

并将它与 tile layout 组合：

```python
ComposeLayout(swizzle, tile)
```

tile layout 先产生一个 linear memory address。swizzle 随后对该地址做 permutation。
把这两层分开，比把 XOR permutation 强行塞进 affine layout 模型更清晰。

## 为什么需要 Swizzle

shared memory 分为 32 个 bank，每个 bank word 保存 4 byte。当一次访问中的多个 lane
触碰同一个 bank 中的不同地址时，这次访问会因 bank conflict 被串行化。

普通 row-major tile 可以从结构上产生这种 conflict。考虑一个 row-major layout 的 `(8, 64)`
float16 tile：

```python
TileLayout(S[(8, 64) : (64@m, 1@m)])
```

逻辑元素 `(i, j)` 的 linear element address 为：

```text
m = 64 * i + j
```

每行有 64 个 float16 值，也就是 128 byte。这正好是一整条 shared memory bank line。
如果一个 warp 沿着固定 `j` 的列向下读，每跨一行都会前进完整的 128-byte line。
bank index 会重复，因此跨行 column read 会塌缩到同一个 bank 上。

swizzle 通过让低地址 bit 依赖更高的 row bit 来改变这一点。原本会反复落在同一个 bank
上的列会被散布到不同 bank 上。

## Swizzle 变换

`SwizzleLayout` 由三个整数参数控制：

```text
per_element = M
swizzle_len = B
atom_len    = S
```

输入是 linear element address `m`。

`m` 的低 `M` bit 保持不变。这会保留一个小的连续元素 group。更高 bit 会向下移动到一个临时值中：

```text
x = m >> M
```

然后，把 `x` 中位置 `[S, S + B)` 的 bit group XOR 到 `x` 的 `[0, B)` bit group 中。
swizzled address 则通过把保持不变的低 `M` bit 放回去形成。

等价地：

```text
mask = (1 << B) - 1

low  = m & ((1 << M) - 1)
x    = m >> M
x2   = x ^ ((x >> S) & mask)

addr = (x2 << M) | low
```

为了让 layout 形式合法，`S` 必须至少为 `B`。

这个变换的重点不是改变 tile 中包含哪些逻辑元素，而是改变这些元素落在 shared memory 中的位置。
MMA 仍然读取同一个逻辑 tile。swizzle 会让物理 bank pattern 更好。

## 选择 Swizzle 参数

在常规使用中，swizzle 参数由 dtype 和 shared-memory swizzle mode 选择。常见模式是
32-byte、64-byte 和 128-byte swizzle。

选择 `per_element` 参数是为了让一个小的 vector-sized group 保持连续。对 float16，
一个 16-byte vector 包含 8 个元素，因此：

```text
M = log2(8) = 3
```

使用 128-byte swizzle 时，layout 使用：

```python
SwizzleLayout(per_element=3, swizzle_len=3, atom_len=3)
```

这会保持 16-byte vector group 完整，同时仍然对更大的 shared-memory address pattern
做足够 permutation，从而打破 column bank conflict。

多数代码不应该手工推导这些参数。dtype 和 descriptor mode 通常会决定它们。对程序员来说，
重要的是 TIRx layout 中的 swizzle、TMA descriptor 和 MMA expectation 三者匹配。

因此，一个 swizzled shared memory allocation 看起来像这样：

```python
tile = TileLayout(S[(8, 64) : (64@m, 1@m)])
swizzle = SwizzleLayout(per_element=3, swizzle_len=3, atom_len=3)

layout = ComposeLayout(swizzle, tile)
```

附加到 shared memory buffer 上的是这个 composed layout。

## 元素的 Bank 和 Line

要看 swizzle 是否有帮助，可以把 swizzled element address 转换回 shared memory bank。

令 `addr` 为 swizzled element address，`b` 为元素大小（byte）。byte address 是：

```text
byte = addr * b
```

bank 是：

```text
bank = floor(byte / 4) mod 32
```

128-byte bank line 是：

```text
line = floor(byte / 128)
```

对 float16，`b = 2`，因此 bank 公式变为：

```text
bank = floor(addr / 2) mod 32
```

下面的 worked example 会使用这个公式。

## 示例：`(8, 64)` float16 Tile 上的 128B Swizzle

回到 row-major float16 tile：

```text
m = 64 * i + j
```

使用：

```python
SwizzleLayout(per_element=3, swizzle_len=3, atom_len=3)
```

变换变为：

```text
x    = m >> 3
addr = ((x ^ ((x >> 3) & 7)) << 3) | (m & 7)
```

由于：

```text
m = 64 * i + j
```

可以写成：

```text
q = floor(j / 8)
r = j mod 8
```

swizzled address 为：

```text
addr = 64 * i + 8 * (q xor i) + r
```

现在看列 `j = 0`。此时 `q = 0` 且 `r = 0`，因此：

```text
addr = 72 * i
```

对 float16，bank 是：

```text
bank = floor(addr / 2) mod 32
```

因此八行映射到：

```text
i = 0: bank 0
i = 1: bank 4
i = 2: bank 8
i = 3: bank 12
i = 4: bank 16
i = 5: bank 20
i = 6: bank 24
i = 7: bank 28
```

现在这一列会触碰八个不同 bank。conflict 消失了。

如果没有 swizzling，同一列的地址为：

```text
m = 64 * i
```

因此：

```text
bank = floor(64 * i / 2) mod 32 = 0
```

每一行都落在 bank 0 上，因此访问会被串行化。swizzle 只改变物理 placement，但这已经足以把
column access 变成 conflict-free access。

这个保证依赖于按设计方式使用 swizzle。dtype、swizzle width 和 access shape 必须匹配
TMA 与 MMA descriptor mode。128-byte float16 swizzle 是围绕相关的 16-byte row chunk
和 Tensor Core access pattern 设计的。它并不承诺任意 shared memory access 都会变成
conflict free。本章开头的 demo 可以直观看到这一点：选择 dtype 和 swizzle mode，观察一列
在没有 swizzle 时塌缩到一个 bank 上，而应用匹配 swizzle 后会散布到 bank view 中。

## 设计理由

layout API 遵循三个设计选择。

第一，它支持一般 shape。硬件 tile 并不总是 2 的幂。global tensor、shared memory stage、
TMEM accumulator 和 scale-factor buffer 的 shape 往往来自容量限制或算法选择。layout 模型把这些
shape 视为正常情况。

第二，映射方向是从逻辑坐标到物理坐标。这个方向很重要，因为 replication 很常见。一个逻辑元素
可能位于多个物理位置。logical-to-physical map 可以直接把它表示为一组坐标。

第三，硬件轴是显式的。layout 不使用匿名维度，也不依赖后续上下文来解释它们。`tx`、
`tid_in_wg`、`laneid`、`warpid`、`TLane` 和 `TCol` 之间的区别写在 layout 本身里。

合法性和可行性检查并不只由 layout 对象负责。layout 可以说明数据放在哪里。更高层的
tile primitive 会决定给定操作能否合法且高效地使用这种 placement。这种分离让 layout API
保持小巧，同时仍然给编译器足够信息来 dispatch 真实硬件操作。
