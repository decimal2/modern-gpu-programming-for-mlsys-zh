(chap_tma)=
# 异步数据移动：TMA

:::{admonition} 概览
:class: overview

- TMA 是用于在全局内存和共享内存之间异步复制 tile 的硬件引擎。一个线程发起复制，引擎负责移动字节。
- 一次 TMA 复制由 tensor-map descriptor 描述。该 descriptor 会告诉引擎全局张量形状、stride、tile 坐标以及共享内存 swizzle 模式。
- 在加载路径上，TMA 可以在写入共享内存时对 tile 做 swizzle，使 tile 直接落在 Tensor Core 期望的布局中。
- TMA load 通过带字节计数跟踪的 `mbarrier` 完成。TMA store 使用 commit group 和 wait group。
:::

Tensor Core 只有在有数据可消费时才有用。在 GEMM 或 attention kernel 中，一旦流水线填满，数学计算可能受计算限制 ({ref}`chap_performance`)，但只有下一个操作数 tile 及时到达，流水线才能保持填满。

移动 tile 的旧方法是让线程自己复制。每个线程计算地址，从全局内存发起 load，并把值 store 到共享内存中。这种方法可行，但它会把 warp 指令花在地址算术和复制簿记上，而不是计算上。它还会让复制路径出现在本应为 Tensor Core 供数的同一批 warp 的指令流中。

Tensor Memory Accelerator，简称 TMA，把这部分工作移到硬件复制引擎中。一个线程发起 tile 复制。随后复制引擎在全局内存和共享内存之间异步移动一个矩形 tile。当引擎移动字节时，CTA 中的其他部分可以继续执行其他工作。

TMA 还处理了一部分布局问题。Tensor Core 不仅需要共享内存中有正确的值，还需要这些值处在正确的共享内存布局中。在加载路径上，TMA 可以在写入 tile 时应用共享内存 swizzle。这样 tile 就能直接落入后续 MMA 期望的布局。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/tma_intro.html" title="TMA: the Tensor Memory Accelerator" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：TMA 将一个 tile 从全局内存复制到共享内存。切换 swizzle 模式，并悬停在源单元格上查看它在共享内存中的落点。*

## 一个线程发起，硬件移动 tile

一次 TMA 复制从一个发起线程开始。该线程不会遍历 tile 中的所有元素。它向硬件给出复制描述，然后由 TMA 引擎执行传输。

主要输入是 tensor-map descriptor。该 descriptor 描述全局张量以及应该如何从中读取 tile。它记录张量形状、stride、元素大小、tile 形状和 swizzle 模式等信息。发起线程还会提供 tile 应该落入的共享内存地址。

指令发出后，复制会异步运行。发起线程可以继续执行。CTA 中的其他线程也可以继续执行。传输现在由 TMA 引擎负责，而不是由普通 load 和 store 指令组成的循环负责。

这给 kernel 提供了两种不同方式来表达同一个逻辑操作：“复制这个 tile”。

一种路径是线程复制。线程协作从全局内存 load，并 store 到共享内存。这让 kernel 可以直接控制每一次访问，但会消耗线程指令和寄存器来进行地址计算。

另一种路径是 TMA 复制。一个线程发起传输，硬件复制引擎执行矩形复制。这是大型规则 tile 的自然路径，尤其适用于 Tensor Core kernel 使用的操作数 tile。

这两条路径有不同的同步规则和不同的性能行为。选择哪一条是一个 dispatch 决策。布局告诉 kernel 它想要什么内存排列。scope 告诉它哪些线程或 CTA 参与其中。dispatch 决定复制是由普通线程代码实现，还是由 TMA 实现。

## Swizzled 布局

移动 tile 还不够。tile 还必须以 Tensor Core 能高效读取的布局放入共享内存。

这就是使用 TMA swizzling 的地方。当 TMA 把 tile 写入共享内存时，它可以置换共享内存地址模式。全局内存中的 tile 仍然是一个逻辑矩形，但共享内存中的目标布局可以被 swizzle。

swizzle 模式是 TMA descriptor 的一部分。一旦 descriptor 设置完成，发起线程就不需要手动应用 swizzle。引擎会在字节落入共享内存时应用它。

关键要求是一致性。TMA descriptor、共享内存 tile 布局以及后续 MMA 指令都必须描述同一种布局 ({ref}`chap_data_layout`)。如果 TMA 用一种 swizzle 写入 tile，而 MMA 却按另一种 swizzle 去读取，硬件仍会严格执行它收到的请求。只是这些字节会以不适合计算的方式排列。

在这里，布局记法不再只是簿记工具。DSL 使用的布局必须匹配 TMA descriptor 和 Tensor Core 指令使用的硬件布局。例如，如果 kernel 声明某个操作数 tile 存在 128-byte swizzled 布局中，TMA descriptor 就必须使用匹配的 swizzle 模式，MMA dispatch 也必须期望同样的共享内存排列。上面的 demo 可以在无 swizzle 和 128-byte swizzle 之间切换；悬停在源元素上即可查看应用 swizzle 后它落在哪里。

理解 swizzle 的一个有用方式是：TMA 并不改变逻辑 tile。它改变的是逻辑元素在共享内存中的物理落点。后续 MMA 仍然消费同一个逻辑 A 或 B tile。swizzle 只决定该 tile 如何跨共享内存 bank 排列。

## 用于 tiling 和 swizzling 的 3D TMA

普通 TMA 复制会移动一个扁平的 2D tile，但 Tensor Core 期望的共享内存布局通常会被 *tiled* 成 swizzle atom（来自 {ref}`chap_data_layout` 的 8 x 128-byte atom）。TMA 通过额外的 descriptor 维度处理这一点。**3D TMA** 将共享内存盒子描述为 `(group, row, col)`，其中 group 维度跨 atom 前进，内部两个维度在一个 atom 内寻址。一次 3D 复制随后既会逐 atom 布置 tile（tiling），又会在每个 atom 内应用 swizzle，因此数据到达时已经处在 MMA 期望的布局中，不需要单独的 tiling 或 swizzling pass。

```{raw} html
<div style="overflow-x:auto;">
<iframe class="demo-tma3d" src="../demo/tma_3d.html" title="Tiling and swizzling with 3D TMA" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：一次按 (group, row, col) 寻址的 3D TMA 复制，将 tile 分块放入 swizzled 共享内存。*

选择 swizzle *格式* 与这种 tiling 绑定。更宽的 swizzle 会把一列分散到更多 bank，因此在可用时默认使用 128-byte swizzle，但 N-byte atom 需要 tile 的连续维度填满它。因此，由于形状约束而较小的 tile 不能使用 128-byte swizzle，必须降到 64-byte 或 32-byte：经验规则是选择 tile 能填满的最大 swizzle ({ref}`chap_data_layout`)。下面的 demo 直接展示了这个约束：在 16 x 16 tile 上使用 128-byte swizzle，只有当 tile 被拆成与 atom 匹配的 16 x 8 group 后才会无冲突。

```{raw} html
<div style="overflow-x:auto;">
<iframe class="demo-tma3d" src="../demo/tiling_constraint.html" title="Swizzle imposes a tiling constraint" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
<script>
(function () {
  window.addEventListener('message', function (e) {
    var d = e.data;
    if (!d || d.type !== 'demoHeight' || !d.height) return;
    document.querySelectorAll('iframe.demo-tma3d').forEach(function (f) {
      if (e.source === f.contentWindow) f.style.height = d.height + 'px';
    });
  });
})();
</script>
```
*交互：在 16 x 16 tile 上使用 128-byte swizzle；当分块为 16 x 8 group 后变为无冲突。*

## 完成：Loads

复制是异步的，因此仅仅发起复制还不够。消费者不能只因为 TMA 指令已经发出就读取共享内存 tile。只有在引擎完成字节写入之后，读取该 tile 才是安全的。

对于 TMA loads，完成信号是一个 `mbarrier` ({ref}`chap_async_barriers`)。

通常的序列是：

1. 为流水线 stage 初始化或复用一个 `mbarrier`；
2. 告诉 barrier 这次 TMA 传输预计写入多少字节；
3. 发起 TMA load；
4. 让 TMA 引擎在字节到达时更新 barrier；
5. 让消费者在读取共享内存 tile 前等待 barrier phase。

字节计数通过如下操作设置：

```text
mbarrier.arrive.expect_tx(bytes)
```

这会做两件事。它记录预期传输大小，同时也执行发起线程在 barrier 上的 arrive。barrier 并不会仅因为这个调用发生而完成。它仍会等待 TMA 引擎报告预期字节已经到达。

随着传输推进，引擎会对 barrier 执行 complete-tx 更新。只有两个条件都满足后，barrier phase 才会翻转：arrival count 已满足，并且 pending byte count 降为零。

消费者随后等待该 barrier。一旦针对预期 phase 的等待完成，共享内存 tile 就准备好了。此时 MMA 路径可以安全地读取它。

![TMA load 同步流程](../img/tma_sync_flow.png)

这是其他异步生产者-消费者交接所使用的同一种 barrier 模型。生产者是 TMA 引擎。消费者是 MMA 路径，或任何其他读取共享内存 tile 的代码。barrier 是它们之间的显式交接。

## 完成：Stores

TMA stores 以相反方向移动数据，从共享内存到全局内存。它们也是异步的，但完成机制不同。

TMA load 通常会供给同一 kernel 内的消费者。MMA 路径需要知道共享内存 tile 何时准备好。这就是 load 路径使用 `mbarrier` 的原因。

TMA store 通常把最终数据写出到全局内存。通常没有立即在 kernel 内等待该存储结果的消费者。kernel 主要需要知道的是：何时可以安全复用共享内存缓冲区，或结束 store 序列。

为此，TMA stores 使用 commit group 和 wait group。kernel 发出一个或多个 stores，提交该 group，稍后等待该 group drain。等待完成后，从 kernel 的角度看，该 group 中的 stores 已经完成，store 使用的共享内存区域可以安全复用。

因此规则很简单：

```text
TMA load:  wait through an mbarrier with byte-count tracking
TMA store: wait through a commit group and wait group
```

这两种机制在不同交接点服务于同一个目的。Loads 需要让共享内存 tile 对后续消费者可见。Stores 需要确保外发传输完成，然后 kernel 才能复用源存储，或依赖该 store 已经 drain。

## 为什么 TMA 对流水线很重要

当 TMA 成为流水线的一部分时最有用。kernel 可以在 Tensor Core 计算当前 tile 的同时，发起未来 tile 的 load。load 在后台运行。compute 在前台运行。当未来 tile 变成当前 tile 时，barrier 将两者连接起来。

典型 GEMM loop 会反复使用这种结构。共享内存的一个 stage 保存 MMA 当前消费的 tile。另一个 stage 正在由 TMA 填充。随着 loop 推进，角色轮换。在 MMA 读取某个 stage 之前，它会等待该 stage 的 load barrier。在 TMA 覆盖某个 stage 之前，kernel 会确保前一个消费者已经用完它。

这就是为什么 TMA 和 `mbarrier` 通常一起出现在 Blackwell 和 Hopper 风格的 kernel 中。TMA 给 kernel 一个异步复制引擎。barrier 给 kernel 一种精确方式来判断复制的字节何时准备好。
