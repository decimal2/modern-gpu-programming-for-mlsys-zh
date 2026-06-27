(chap_async_barriers)=
# 异步协调：mbarriers

:::{admonition} 概览
:class: overview

- TMA 和 Tensor Core 都是异步的，因此发出工作并不等于完成工作，消费者需要显式完成信号。
- mbarrier 就是这个信号：生产者 arrive，消费者 wait，并且它会跟踪 arrival count 以及（对 TMA 而言）byte count。
- 每个 barrier 都携带一个每轮翻转的 *phase*；等待正确的 phase 才能安全地 gate 住消费者。
:::

TMA ({ref}`chap_tma`) 和 Tensor Core ({ref}`chap_tensor_cores`) 操作都是异步的。当 kernel 发出 TMA load 或 `tcgen05` MMA 时，发起线程不会等待操作完成。该指令只是提交给硬件引擎；实际的数据移动或矩阵操作会与程序其余部分并行继续执行。

这很有用，因为它让内存移动和计算能够 overlap。它也意味着程序顺序不足以证明数据已经准备好。后续指令可能会在前面的异步操作完成前运行。如果 TMA 仍在写共享内存 tile 时 MMA 就开始读取它，MMA 会读到不完整的数据。如果 epilogue 在 Tensor Core 写完累加器前读取 TMEM，它会读到错误值。如果 kernel 等待了错误条件，它可能永远无法推进。

因此，kernel 需要在每个异步交接点使用显式完成信号。`mbarrier` 就是这个信号。生产者在工作完成时 arrive 到 barrier，消费者在使用产生的数据前 wait 该 barrier。同一机制用于 TMA 到 MMA 的交接、MMA 到 epilogue 的交接，以及跨流水线 stage 的 buffer 复用。

barrier 不只是一次性的 flag。它携带一个 phase bit，并且每当 barrier 完成一轮 arrivals 后，该 phase bit 就会改变。phase 让一个 barrier 可以在许多 loop iteration 中复用，而不会把一次 iteration 的完成与另一次 iteration 的完成混淆。

## mbarrier

`mbarrier` 是 memory barrier 的缩写，是存储在共享内存中的硬件同步对象。从概念上说，它包含两部分状态：arrival counter 和 phase bit。counter 告诉 barrier 当前轮次还缺少多少次 arrival。phase bit 告诉 kernel 该 barrier 当前处于哪一轮。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/mbarrier_mechanism.html" title="mbarrier data structure and APIs" loading="lazy"
        style="width:100%; min-width:1320px; height:620px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：`mbarrier` 状态视图，显示 arrival counter、phase bit 以及 `init`、`arrive` 和 `wait` 操作；点击字段可聚焦。*

barrier 从初始化开始。在 `init` 期间，kernel 设置该 barrier 应期待多少次 arrival。barrier 从 phase 0 开始，并把 counter 加载为该 expected arrival count。从那一刻起，barrier 会等待所有必需的生产者或资源使用者报告自己已经完成。

一次 arrival 会减少 barrier 仍在等待的工作量。kernel 的不同部分可以用不同方式 arrive 到 barrier，这些区别很重要。

对于 TMA loads，常见 arrival 路径是 tx-count arrival。诸如 `mbarrier.arrive.expect_tx(bytes)` 的操作会做两件事。首先，它算作发起线程在 barrier 上的一次 arrival。其次，它记录 TMA 引擎预计传输的字节数。barrier 不会仅因为发起线程已经 arrived 而完成。它还会等待 TMA 引擎随着传输完成而 drain 字节计数。只有两个条件都满足后 phase 才会翻转：普通 arrival count 已降为零，pending tx byte count 也已降为零。

这就是为什么不应把 `expect_tx` 理解为“又一次普通 arrival”。它为异步复制设置了字节预算。硬件稍后通过 complete-tx 更新来统计实际复制完成。只有 arrivals 和字节传输都完成时，barrier 才完成。

对于 Tensor Core 工作，arrival 路径不同。`tcgen05` MMA 不会仅因为 MMA 已经发出就自动推进 barrier。kernel 必须把一次 barrier arrival 显式附加到 commit 路径上，例如通过 `tcgen05.commit.mbarrier::arrive` 操作。当被提交的 group 完成时，Tensor Core 侧会执行 barrier arrival。如果 kernel 忘记了这次 commit arrival，等待该 barrier 的消费者会永远等待。

普通线程也可以直接 arrive 到 barrier。当普通线程代码是生产者时，或者当一组线程宣布自己已经用完某个资源时，会使用这种方式。例如，消费者读完一个共享内存 buffer 后，可以 arrive 到一个 barrier，告诉生产者该 buffer 可以复用了。

等待是同一协议的消费者侧。消费者会一直等待，直到 barrier 完成当前 iteration 所期望的 phase。只有这样，读取数据或复用该 barrier 保护的资源才是安全的。

关键点是，异步硬件不只是先于程序运行；它也通过 barrier 报告完成。TMA 可以发出共享内存 tile 已准备好的信号。Tensor Core 工作可以发出 TMEM 结果已准备好的信号。普通线程可以发出 buffer 不再被使用的信号。barrier 给所有这些情况提供了同一种生产者-消费者形状：生产者 arrive，消费者 wait。

## Phase 跟踪

barrier 通常不是只分配给一次使用。流水线化的 K-loop 可能执行同一个交接数百次，而为每次 iteration 分配新的共享内存 barrier 并不实际。相反，kernel 保持一小组固定 barrier，并随着 loop 推进复用它们。

phase bit 让这种复用变得安全。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/phase_tracking.html" title="mbarrier phase tracking" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：一个在多次流水线 iteration 间复用的 barrier，展示每轮完成后 phase bit 如何翻转。*

每当 barrier 完成当前轮的全部 arrivals 时，它都会翻转 phase：phase 0 变成 phase 1，phase 1 变成 phase 0，如此往复。wait 操作会检查消费者期望的 phase。这个 expected phase 由 kernel 保存在寄存器中。某个 stage 成功等待一轮后，kernel 会在下一轮使用该 barrier 前切换自己的 local phase 值。

这防止 kernel 把旧完成误认为新完成。假设某个 barrier 曾用于一次 TMA load，并且已经完成。如果下一次 loop iteration 在不跟踪 phase 的情况下复用同一个 barrier，消费者可能观察到上一次完成，并错误地认为新的 load 已经准备好。phase bit 将这两轮分开。Iteration 0 等待一个 phase，iteration 1 等待相反的 phase，iteration 2 再等待第一个 phase，这个模式持续下去。

在真实流水线中，簿记通常按 stage 进行。kernel 有固定数量的共享内存 stage、匹配数量的 barrier，以及一小组保存在寄存器中的 phase 值。随着 loop 推进，每个逻辑 iteration 映射到一个物理 stage，phase 值告诉 wait 操作它正在等待该物理 barrier 的哪一轮。

这就是为什么后面的 GEMM 代码不需要每个 K tile 一个 barrier ({ref}`chap_gemm_async`)。它需要的是每个可复用 stage 一个 barrier，再加上 phase tracking。stage index 选择共享内存 buffer 和 barrier。phase 值区分该 stage 的当前使用与上一次使用。

**用你的 agent 试试**：给它一个 two-stage pipeline，并让它跟踪四次 iteration。对每次 iteration，列出 stage index、local phase 值、barrier 何时翻转，以及如果 stage 复用前没有切换 phase 会出什么问题。

## 同步规则

一旦 barrier 和 phase 机制清楚，tensor-core kernel 中的同步模式就相当机械。每当一条路径产生数据，或释放另一路径将消费的资源时，交接都必须显式完成。

有三种常见情况。

第一种情况是线程代码为异步引擎产生数据。如果线程写共享内存，而后续 TMA store 或 MMA 指令会读取该共享内存，kernel 必须在引擎读取前让线程写入可见。这需要适当的线程级同步或 fence。具体指令取决于交接 scope，但原因始终相同：引擎不能在生产线程完成写入前观察到共享内存 buffer。

第二种情况是 TMA 为 MMA 产生数据。TMA load 异步填充共享内存 tile。MMA 路径不能仅因为 TMA 指令已经发出就推断该 tile 已准备好。TMA 操作必须与 `mbarrier` 关联，MMA 路径必须在读取 tile 前等待该 barrier。

第三种情况是 MMA 为 epilogue 产生数据。`tcgen05` MMA 异步地把结果写入 TMEM。在 Tensor Core 完成相关工作之前，epilogue 不能安全读取累加器。因此 MMA commit 路径会 arrive 到 completion barrier，epilogue 在读取 TMEM 前等待该 barrier。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/mbarrier_tma_timeline.html" title="mbarrier signalling TMA completion" loading="lazy"
        style="width:100%; min-width:1320px; height:700px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：一次 TMA load 通过 `mbarrier` 发出完成信号。MMA 路径在读取共享内存 tile 前等待 barrier。Tensor Core 到 epilogue 的交接遵循同样的形状，只是执行 arrival 的是 Tensor Core commit 路径，而不是 TMA。*

同样的思想也适用于资源复用。barrier 不只是 data-ready 信号。它也可以是“资源空闲”信号。共享内存 stage 不能在旧 tile 的所有消费者完成前被覆盖。TMEM 区域不能在前一个使用者完成读写前被复用。在这些情况下，arrival 表示“我已经用完这个资源”，wait 表示“现在可以安全地为下一个 stage 复用这个资源”。

这才是阅读流水线化 GEMM kernel 中同步的正确方式。wait 和 arrive 并不是作为防御性编程散落在各处。每一个都标记一次具体的所有权转移：tile 变得就绪，累加器变得可读，或者 buffer 变得可复用。一旦识别出这些交接，控制流就容易理解得多。
