# 面向 MLSys 的现代 GPU 编程

机器学习系统位于现代 AI 工作负载的核心。在这些系统中，性能往往取决于少数几个 GPU kernel 的质量。Attention kernel、LLM prefill 和 decode kernel、低精度 block-scaled GEMM、融合的 MoE 层，以及其他大型融合 kernel，都会直接影响训练和服务的端到端速度。

然而，要让这些 kernel 跑得快，我们需要的不只是一些优化技巧清单。现代 GPU 已不再只是旧设计的简单变体。近年的架构引入了更丰富的内存空间、新的访问模式，以及越来越专用的执行单元。要把它们编程好，我们既需要清晰的硬件心智模型，也需要实际理解高性能 kernel 是如何构建的。本书讨论的正是这两点。

本书遵循一个简单的推进顺序：先理解 GPU 硬件，再学习我们将使用的编程模型，最后逐步构建最先进的 kernel。我们的主要目标是 Blackwell 这一代 GPU，主要贯穿示例是快速矩阵乘法（GEMM）和 FlashAttention。在此过程中，我们还会学习 GPU 优化背后的核心要素：数据布局、异步数据移动和异步协同。

本书材料源自 Carnegie Mellon University 的 [Machine Learning Systems](https://mlsyscourse.org/) 课程系列。为了让这些思想更易学习、更易运行，本书使用 **TIRx** Python DSL 逐步构建真实的 GPU kernel 示例。TIRx 贴近硬件，让我们可以推理低层控制，同时仍然通过可运行代码来学习。

## 本书组织方式

- **第一部分，理解 GPU。** 本部分介绍 GPU 的整体组织、编写高速 kernel 的通用方法，以及数据布局、异步内存操作和协同等关键概念。它建立后续内容所依赖的硬件直觉。
- **第二部分，TIRx 概览。** 本部分介绍 TIRx 的关键组成，它们是全书代码示例的基础。
- **第三部分，GEMM：从分块到 SOTA。** 完整讲解如何优化 tiled GEMM，逐步加入 TMA 流水线、persistent scheduling、warp specialization 和 2-CTA cluster。
- **第四部分，Flash Attention 4。** 使用第三部分的技术构建完整的 attention kernel：两个 MMA，中间插入 softmax、online-softmax rescaling、causal masking 和 GQA。
- **参考资料。** TIRx 语言参考和编译器内部机制。

```{toctree}
:caption: 第一部分，理解 GPU
:maxdepth: 1

chapter_background/index
chapter_performance/index
chapter_data_layout/index
chapter_layout_generations/index
chapter_tma/index
chapter_tensor_cores/index
chapter_tmem/index
chapter_async_barriers/index
chapter_clc/index
```

```{toctree}
:caption: 第二部分，TIRx 概览
:maxdepth: 1

chapter_intro_tirx/index
chapter_tirx_layout_api/index
```

```{toctree}
:caption: "第三部分，GEMM：从分块到 SOTA"
:maxdepth: 2

chapter_gemm_basics/index
chapter_gemm_async/index
chapter_gemm_advanced/index
```

```{toctree}
:caption: 第四部分，Flash Attention 4
:maxdepth: 2

chapter_flash_attention/index
```

```{toctree}
:caption: 参考资料
:maxdepth: 1

appendix/index
appendix/debugging_warp_specialized
tirx_guide/arch/index
tirx_guide/language_reference/index
```
