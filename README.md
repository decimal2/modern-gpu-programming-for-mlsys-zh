# 面向 MLSys 的现代 GPU 编程

> 本仓库是 [mlc-ai/modern-gpu-programming-for-mlsys](https://github.com/mlc-ai/modern-gpu-programming-for-mlsys) 的中文翻译版，由 Codex 基于原仓库内容翻译生成。

本书以循序渐进的方式讲解现代 GPU kernel 编程：**理解 GPU 硬件 → 学习如何编程 → 编写最先进的 kernel。** 它把 Blackwell 级 GPU 本身作为真正的主题，包括它的内存层次结构和 Tensor Memory、Tensor Core 与异步数据移动引擎、warpgroup 和 cluster。承载这些内容的是 **TIRx** (Tensor IR neXt)，一个用于在 IR 层编写 GPU kernel 的 Python DSL。

📖 **在线阅读：<https://mlc.ai/modern-gpu-programming-for-mlsys/>**

## 内容概览

- **第一部分 — 理解 GPU。** 执行与内存模型、性能模型（roofline、overlap）、数据布局的深入讲解、内存与计算引擎（TMA、Tensor Memory、Tensor Cores）、异步协同，以及高级调度（CLC）。
- **第二部分 — 使用 TIRx 编程 GPU。** 通过一个可运行的 single-MMA GEMM 介绍 TIRx，包括 scope、layout、dispatch 以及编译如何工作，另有张量布局模型（`TileLayout`、命名轴、swizzle）。
- **第三部分 — GEMM：从分块到 SOTA。** 从 tiled GEMM 出发，逐步加入 TMA 流水线、persistent scheduling、warp specialization 和 2-CTA cluster。
- **第四部分 — Flash Attention 4。** 使用第三部分的技术构建完整的 attention kernel：两个 MMA，中间插入 softmax、online-softmax rescaling、causal masking 和 GQA。
- **参考资料。** TIRx 语言参考和编译器内部机制。

## 本地构建本书

本书是一个 [Sphinx](https://www.sphinx-doc.org/) 站点（Markdown/MyST + reStructuredText）：

```bash
pip install -r requirements-docs.txt
sphinx-build -b html . _build/html
```

### 预览

```bash
python -m http.server -d _build/html 8000
```

打开 <http://localhost:8000>。如果是在远程机器上，服务器会在那里运行，因此需要转发端口：`ssh -L 8000:localhost:8000 user@your-server`，然后在本地打开该 URL。（VS Code Remote SSH 会自动转发。）

## 运行 kernel（需要 Blackwell GPU）

本书中的 kernel 面向 Blackwell (`sm_100a`)，因此运行它们需要 Blackwell GPU（例如 B200）、TIRx 编译器，以及带 CUDA 构建的 PyTorch。

**1. 安装 TIRx 编译器。** 它随 Apache TVM wheel 中的 `tvm.tirx` 模块一起发布：

```bash
pip install apache-tvm
```

验证：

```bash
python -c "import tvm, tvm.tirx; print(tvm.__version__)"
```

**2. 安装 PyTorch**，选择与 GPU 匹配的 CUDA 构建（用于示例输入和参考校验），见 <https://pytorch.org>。

**3.（可选）参考 kernel。** 完整的 GEMM 和 Flash Attention 4 kernel 位于配套的 `tirx-kernels` 包中（从 checkout 执行 `pip install -e .`）；例如可用 `python -m tirx_kernels.test --kernel fp16_bf16_gemm` 运行。

TIRx 通过 Python 源码检查来解析 kernel 源码，因此示例应放在文件或 notebook cell 中，而不是放在 `python -c` 里。

## 部署

每次 push 到 `main` 后，GitHub Actions (`.github/workflows/build_deploy.yaml`) 都会自动构建并发布到 <https://mlc.ai/modern-gpu-programming-for-mlsys/>。
