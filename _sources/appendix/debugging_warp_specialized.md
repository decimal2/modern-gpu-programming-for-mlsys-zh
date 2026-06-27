(chap_warp_spec_debug)=
# 调试 Warp-Specialized 内核

{ref}`chap_gemm_advanced` 中的 GEMM 步骤 7-9 将 TMA load、`tcgen05` MMA 和 TMEM/SMEM writeback 重叠起来。同样的调试方法也适用于 Flash Attention 的交接：先识别各个角色，再识别每个角色拥有的存储，最后用这个模型核对生成的 CUDA。

不要一开始就重写内核。先确认运行本身有效，再检查生成的 CUDA。排除环境问题和编译期问题之后，这类内核的运行时失败通常可以归结为某个交接被破坏：未初始化的 barrier、错误的 arrival count、藏在角色 guard 里的 collective、陈旧的 barrier phase，或者在 producer 的写入可见之前就复用了存储。

## 调试内核之前

先排除运行时上下文问题：

```bash
python -c "import tvm, tvm.tirx; print(tvm.__file__, tvm.__version__)"
python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
```

这些内核面向 Blackwell（`sm_100a`）。如果 Python 导入的是过期的 TVM checkout，或者 GPU 不是 Blackwell 级别，请先修复这些问题，再修改内核。然后先运行内核最小的正确性检查，例如 `run_correctness()`，再看性能。

## 调试流程

1. 用仍然会失败的最小 shape 复现问题。如果失败是 illegal memory access，下一次运行前先重启 Python。
2. 如果编译失败，先检查已安装的 API、target、`dispatch=` 和 buffer scope，再阅读运行时同步代码。
3. 保存 `inspect_source("cuda")` 输出。重新阅读 Python 之前，先在其中搜索 role guard、`mbarrier_init`、`tcgen05`、`cp.async.bulk.tensor` 和 `cta_sync()`。
4. 为失败的内核路径写出 roles / storage / handoff / lifetime 表。
5. 用这张表核对生成的 CUDA：barrier init 位于角色分支之前，TMA producer、MMA issuer、writeback group 符合预期，并且 warpgroup-only 分支内没有 CTA-wide collective。
6. 将本次运行归类为 deadlock、crash、wrong result 或 correct-but-slow，然后使用下面对应的小节。
7. 每次只改一个交接点：init count、arrive/wait phase、role guard、fence、TMA store drain、TMEM alloc/dealloc 或 tile-scheduler advance。
8. 重新运行正确性检查后再测性能。

## 可迁移的方法

对于任何异步内核，改代码之前先做一个小工作表：

| 项目 | 要记录的内容 |
|---|---|
| Roles | 发起每个异步操作的确切 threads、warps、warpgroups 或 CTAs。 |
| Storage | 每一步中每个 tile 的实际位置：GMEM、SMEM、TMEM 或寄存器。 |
| Handoff | producer、consumer、signal object、arrival count、phase，以及让数据可见的 fence 或 drain。 |
| Lifetime | 每个存储槽最早可以被复用、读回或释放的位置。 |

然后用工作表核对生成的 CUDA：

- Role guard 与 roles 表匹配。
- Barrier init 出现在带 guard 的角色分支之前。
- Collective 操作没有被 lane、warp 或 warpgroup guard 意外缩窄。
- Arrive/wait phase 与 handoff 表匹配。
- TMA store drain、TMEM dealloc 和 SMEM 复用只发生在 lifetime 表判定合法之后。

同一张工作表既可用于 TMA->MMA->writeback GEMM pipeline，也可用于 Flash Attention 中的 score/softmax/value/correction 交接。

## 如果编译失败

先修复编译期失败，再调试运行时同步：

| 现象 | 可能区域 | 首先检查 |
|---|---|---|
| Unknown TIRx API 或 attribute error | 安装的 wheel 与教程代码不匹配 | 打印 `tvm.__file__` 和 `tvm.__version__`；将 API 名称与 {ref}`chap_language_reference` 对照。 |
| 不支持的 `dispatch=` | 所选 target 或 primitive 不支持该路径 | 检查 `dispatch` 参数和 target capability；本教程中的 `tcgen05` 路径需要 Blackwell。 |
| Buffer scope mismatch | 某个 buffer 正通过错误的硬件路径使用 | 检查工作表中的 storage 行：TMEM 必须通过 `tcgen05` 访问，TMA 操作数必须使用兼容的 GMEM/SMEM 布局。 |
| 编译成功但生成的 CUDA 缺少预期路径 | Dispatch 没有按预期 lowering | 修改算法之前，先检查生成的 CUDA 中是否有 `tcgen05` 和 `cp.async.bulk.tensor`。 |

## 检查生成的代码

对于任何已编译内核，都保存 CUDA，方便搜索和 diff：

```python
from pathlib import Path

cuda_source = ex.mod.imports[0].inspect_source("cuda")
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/my_kernel.cu").write_text(cuda_source, encoding="utf-8")
print(cuda_source)
```

生成代码会这样把 TIRx 构造映射到 CUDA：

| TIRx | 生成的 CUDA |
|------|---------------|
| `wg_id == 0` | `(warp_id_in_cta >> 2) == 0` |
| `wg_id == 1` | `(warp_id_in_cta >> 2) == 1` |
| `warp_id == 0` | `(warp_id_in_cta & 3) == 0` |
| `warp_id == 3` | `(warp_id_in_cta & 3) == 3` |
| `lane_id == 0` | `(((int)threadIdx.x) % 32) == 0` |
| `.init()` internal guard | `((int)threadIdx.x) < 1` (CTA thread 0 only) |
| `elect_sync()` | `tvm_builtin_elect_one_sync_op()` |

阅读完整内核之前，先扫描这些字符串：

| 生成的 CUDA | 检查 |
|---|---|
| `if (threadIdx.x < 1)` | 单个 CTA-thread guard，通常是 barrier initialization |
| `mbarrier_init` | 存在 barrier initialization，且位于角色分支之前 |
| `tcgen05` | 已生成 Tensor Core 路径 |
| `cp.async.bulk.tensor` | copy 已 lowering 为 TMA |
| `cta_sync();` | CTA-wide barrier；它不能位于 `wg_id` 分支内 |

## Step 7 参考骨架

正确编译的 Step 7 内核具有如下顶层形状。下面的 guard 为了可读性使用角色名书写；在生成的 CUDA 中，请搜索上表对应的表达式。

```c
// (1) Barrier inits: top level, CTA thread 0 only
if (threadIdx.x < 1) {
  mbarrier_init(tma2mma[0..1], 1);
  mbarrier_init(mma2tma[0..1], 1);
  mbarrier_init(mma2ld, 1);
  mbarrier_init(ld2mma, 128);   // arrived by all 128 WG0 threads
}

// (2) TMEM alloc: WG0 warp 0, all lanes of the issuing warp
if (wg_id == 0 && warp_id == 0) tcgen05_alloc(..., 512);

// (3) Fences + cta_sync, then phase init: producer=1, consumer=0

// (4) Warp-specialized loop
if (wg_id == 1 && warp_id == 3 && elect_sync) { /* TMA  */ while(valid){ ... next_tile(); } }
if (wg_id == 1 && warp_id == 0 && elect_sync) { /* MMA  */ while(valid){ ... next_tile(); } }
if (wg_id == 0)                                { /* WB   */ while(valid){ ... next_tile(); } }

// (5) Cleanup: issuing warp, no lane guard
cta_sync();
if (warp_id == 0) { tcgen05_relinquish_alloc_permit(); tcgen05_dealloc(..., 512); }
```

修改算法之前先检查这些点：

- Barrier init 位于顶层，而不是 `wg_id` guard 内。
- `tcgen05_alloc` 和 `tcgen05_dealloc` 有 warp guard 但没有 lane guard；发起 warp 的所有 lane 都参与。
- TMA 和 MMA 循环都迭代 `K_TILES` 次。
- Phase init 是 producer=`1`、consumer=`0`。

## 现象映射

从现象入手，但要把它当作线索，而不是最终诊断：

| 线索 | 可能区域 | 首先检查 |
|---|---|---|
| Kernel 挂起，然后 runtime 报告 unspecified launch failure | Deadlock | Barrier init 位置、arrival count、`cta_sync()` 位置和 `next_tile()` 参与情况 |
| Illegal memory access、XID，或之后无关的 CUDA 调用也失败 | Crash / poisoned context | 重启 Python，然后检查指针范围、storage lifetime 和 collective participation |
| 错误行以 128 行或 tile 大小的条带出现 | Sync race 或 tile-index mismatch | Producer/consumer phase、scheduler advance，以及哪个 warpgroup 拥有每个 row stripe |
| `NaN` 或明显无效的值 | Descriptor、operand setup 或未初始化 accumulation | SMEM/TMEM descriptor setup、swizzle/layout 和 accumulator initialization |
| 有限但带模式的错误值 | 陈旧或部分可见的数据 | 缺少 fence、缺少 TMA store drain，或在 lifetime 表允许之前复用了 storage |
| 输出正确但没有预期加速 | Dispatch 或资源问题 | 生成的 CUDA 路径、pipeline depth、occupancy 和 register spill |

## 何时重启 Python

CUDA 错误并不总能自行清理干净。在 illegal memory access、XID 或“CUDA context poisoned”错误之后，后续无关调用（例如 `torch.randn`）可能继续失败。测试下一次修复前请重启 Python 进程，否则你可能是在调试上一次崩溃，而不是当前代码。

## 死锁

按顺序检查：

- **Arrival count 与 init count 不匹配。** 常见情况：`MBarrier.init(128)`，但 `arrive` 被 `if warp_id == 0: if lane_id == 0:` 保护，因此只有 1 个线程 arrive，wait 永远不会返回。

  | Barrier | init(count) | 谁 arrive | Arrivals |
  |---|---|---|---|
  | `TMABar` (tma->mma) | 1 | TMA engine 通过 `arrive(stage, bytes)` | 1 |
  | `TCGen05Bar` (mma->tma, mma->ld) | 1 | MMA warp 通过 `tcgen05.commit` | 1 |
  | `MBarrier` (ld->mma) | 128 | 所有 WG0 线程通过 `arrive` | 128 |

- **Barrier init 嵌套在 `wg_id` guard 内。** `.init()` 会 lowering 为 `if threadIdx.x < 1:`，也就是 CTA thread 0。CTA thread 0 位于 WG0，因此 `if wg_id == 1:` 会阻止所有线程执行 init。Init 必须位于顶层；在 `inspect_source()` 中 `grep mbarrier_init` 来验证。

- **`cta_sync()` 位于 warpgroup 分支内。** `cta_sync` 是 `__syncthreads()`，需要所有 CTA 线程参与。放在 `if wg_id == 0:` 内时，WG1 永远到不了这里。单个 warpgroup 的 barrier 请使用 `T.cuda.warpgroup_sync(10)`。

- **某些 consumer-warpgroup 线程跳过了 `tile_scheduler.next_tile()`。** Scheduler 跟踪的是每线程状态；跳过它的线程可能永久循环。

- **TMA 和 MMA 对 K-tile count 的理解不一致。** 如果 MMA 做的是 `K_TILES - 1` 而不是 `K_TILES`，barrier phase 会漂移，第二个 outer tile 会 deadlock。

- **`PipelineState` initial phase 错误。** Producer 从 `phase=1` 开始，因此第一次 wait 会通过；consumer 从 `phase=0` 开始，因此第一次 wait 会阻塞。如果二者从同一个 phase 开始，第一个 handoff 可能立刻 deadlock。

## Crash 和 Context Poisoning

常见原因：

- **`pool.commit()` 之后还有 `pool.alloc`。** Barrier wrapper 内部会调用 `alloc`。正确顺序是：`tmem_addr -> barrier wrappers -> move_base_to(1024) -> Asmem / Bsmem / Dsmem -> commit()`。
- **`tcgen05.alloc` 或 `tcgen05.dealloc` 带有 lane guard。** 发起 warp 必须所有 lane 参与。`if lane_id == 0:` 只运行一个线程，这是 undefined behavior。
- **`tcgen05.dealloc` 之前缺少 `cta_sync()`。** writeback 仍在读取时，TMEM 已被释放。
- **GMEM 或 SMEM 越界访问。** 缩小到一个 tile，检查 scheduler 的 `m_idx` / `n_idx`，并确认当前 shape 是内核 tile 或 cluster tile 的倍数。

## 错误结果

先按模式对错误输出分类，再做猜测。整条 row stripe 通常指向 producer/consumer phase、tile-index 或 role-ownership mismatch。`NaN` 输出通常指向 descriptor setup、operand setup 或未初始化 accumulation。有限但带模式的错误值通常意味着 consumer 读到了旧 tile、部分写入的 tile，或者 store 尚未 drain 的数据。

- **`tcgen05.commit` 位于 `elect_sync` 外。** 32 个线程都会创建 commit group；其中 31 个空 group 会立即 signal mbarrier。MMA 读取 SMEM 之前，TMA 就可能覆盖它。
- **TMA store 之前缺少 `fence.proxy_async("shared::cta")`。** TMA engine 可能看不到线程写入 SMEM 的数据。
- **TMA store 之后缺少 `cp_async.bulk.commit_group()` 加 `wait_group(0)`。** Store drain 之前，下一个 tile 可能复用 Dsmem。
- **Persistent kernel 在 1024x1024 这样的小尺寸下间歇失败。** 更大的尺寸可能用更长的 K-loop 掩盖 race。重新检查 tile 之间的 phase reset 和 TMA-store commit/wait。
- **`fence.after_thread_sync()` 通常不是修复方法。** MMA-completion mbarrier 已经带有 release-acquire 语义。步骤 8 和 9 只在 writeback 边上保守地添加它，位置是在 `mma2ld.wait` 之后、第一个 `tcgen05.ld` 之前；不要在 TMA-to-MMA 边上常规添加。

## 正确但很慢

如果输出正确但性能远低于预期，使用同样的检查循环：

| 线索 | 可能区域 | 首先检查 |
|---|---|---|
| 生成的 CUDA 没有 `cp.async.bulk.tensor` | Copy 没有 lowering 为 TMA | 检查 `dispatch="tma"`、target capability 和 operand layout |
| 生成的 CUDA 没有 `tcgen05` 路径 | MMA 没有 lowering 为 Blackwell Tensor Core 指令 | 检查 `dispatch="tcgen05"`、target capability 和 operand layout |
| TMA 和 MMA 没有重叠 | Pipeline 太浅，或 phase 将 producer/consumer 串行化 | 检查生成 CUDA 中 wait/arrive/advance 的顺序 |
| 小 shape 正确性良好但大 shape 性能差 | Register spill、occupancy 或 staging-buffer pressure | 检查 compiler resource report；减小 tile size、chunk writeback 或降低 pipeline depth |

## 提交高质量 Issue

如果经过上述检查后问题仍然存在，请先缩小复现，再到 [Apache TVM GitHub 仓库](https://github.com/apache/tvm/issues)提交 issue。请包含：

- `tvm.__file__` / `tvm.__version__` 输出和 GPU capability；
- 能复现失败的最小 shape；
- 失败属于 compile-time、deadlock、crash、wrong result 还是 correct-but-slow；
- 最小内核或 notebook cell 及其正确性检查；
- 保存的 `inspect_source("cuda")` 输出，或能展示可疑 guard、barrier 或 dispatch path 的最小摘录。
