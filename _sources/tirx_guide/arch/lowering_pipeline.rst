..  Licensed to the Apache Software Foundation (ASF) under one
    or more contributor license agreements.  See the NOTICE file
    distributed with this work for additional information
    regarding copyright ownership.  The ASF licenses this file
    to you under the Apache License, Version 2.0 (the
    "License"); you may not use this file except in compliance
    with the License.  You may obtain a copy of the License at

..    http://www.apache.org/licenses/LICENSE-2.0

..  Unless required by applicable law or agreed to in writing,
    software distributed under the License is distributed on an
    "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
    KIND, either express or implied.  See the License for the
    specific language governing permissions and limitations
    under the License.

TIRx lowering 管线
===================

``tvm.compile(mod, target, tir_pipeline="tirx")`` 会将写好的 TIRx module
送入 **tirx pipeline**：这是一组有序的 TIR pass，会把你写下的高级构造
（tile primitive、带 ``TileLayout`` 类型的 buffer、execution-scope id）
转换为拆分后的 **host** + **device** 函数，随后 CUDA backend 会把 device
函数渲染成源码。该管线定义在
``python/tvm/tirx/compilation_pipeline.py``（``tirx_pipeline``）中；本页按顺序介绍这些 pass。

它所处的位置
------------

``tvm.compile`` 首先绑定 target，运行 **tirx pipeline**（下面这些 module 级
pass），然后分别对 host 和 device 函数应用 **finalization** pass，最后把每个
device 函数交给 CUDA code generator：

.. code-block:: text

    authored TIRx  ──BindTarget──▶  tirx_pipeline  ──▶  host func  ──host finalize──▶  C/LLVM
                                          │
                                          └──────────▶  device func ──device finalize──▶  CUDA

Pass 列表
---------

``tirx_pipeline`` module pass 会按下面的精确顺序应用 pass（其中少数受
``PassContext`` 配置控制）：

.. list-table::
   :header-rows: 1
   :widths: 6 32 62

   * - #
     - Pass
     - 作用
   * - 1
     - ``LowerTIRx``
     - 核心 lowering，见下文 `LowerTIRx 内部`_
   * - 2
     - ``UnifyThreadBinding``
     - 合并等价的 thread-axis 绑定，使每个 ``threadIdx`` / ``blockIdx``
       轴只声明一次
   * - 3
     - ``StmtSimplify``
     - statement 级算术化简（arith analyzer）
   * - 4
     - ``LowerTIRxOpaque``
     - 将剩余的 opaque TIRx 构造 lowering 为普通 TIR
   * - 5
     - ``FlattenBuffer``
     - 将多维 ``BufferLoad`` / ``BufferStore`` flatten 为一维
   * - 6
     - ``BF16ComputeLegalize``
     - 将 ``bfloat16`` 计算改写为合法形式（向上转换到 f32）
   * - 7
     - ``NarrowDataType(32)``
     - 在可证明安全时，把索引/循环 ``PrimExpr`` dtype 收窄到 32-bit
   * - 8
     - ``VectorizeLoop``
     - 将 ``T.vectorized`` 循环转换为 vector op（若设置
       ``tir.disable_vectorize`` 则跳过）
   * - 9
     - ``UnrollLoop``
     - 展开标记为 ``T.unroll`` 的循环（以及小的常量循环）
   * - 10
     - ``StmtSimplify``
     - 在 vectorize/unroll 暴露常量后再次化简
   * - 11
     - ``CommonSubexprElim``
     - 将重复子表达式提升为临时变量（若设置 ``tir.disable_cse_tir`` 则跳过）
   * - 12
     - ``FP8ComputeLegalize``
     - 将 ``float8`` 计算改写为合法形式
   * - 13
     - ``VerifyMemory``
     - 检查 host 侧代码没有直接解引用 device memory（安全关卡）
   * - 14
     - ``AnnotateEntryFunc``
     - 将唯一的 PrimFunc 标记为 module 入口点
   * - 15
     - ``SplitHostDevice``
     - 在 ``launch_thread`` 边界处把每个 kernel 拆分为 **host** 函数和
       **device** 函数
   * - 16
     - ``MakePackedAPI``
     - 将 host 函数改写为 packed-func ABI（TVM 调用的 launcher）
   * - 17
     - ``FP8StorageLegalize``
     - 合法化 ``float8`` storage（打包到支持的容器类型中）
   * - 18
     - ``BF16StorageLegalize``
     - 合法化 ``bfloat16`` storage

随后 **Finalization** 会按函数类型运行：

- **host**：``LowerTVMBuiltin``（lower ``tvm_*`` builtin）、``LowerIntrin``
  （target-specific intrinsic）
- **device**：``LowerWarpMemory``（warp-scoped buffer → shuffle）、``StmtSimplify``、
  ``LowerIntrin``

LowerTIRx 内部
--------------

``LowerTIRx`` 本身也是一个小的序列（``src/tirx/transform/lower_tirx.cc``）：

.. code-block:: text

    LowerTIRx = Sequential([ TilePrimitiveDispatch, LowerTIRxCleanup ])

- **``TilePrimitiveDispatch``** 将每个 ``TilePrimitiveCall``（``copy``、
  ``gemm``、``reduction`` 等）替换为其选中 backend dispatch 生成的主体，
  也就是完成变体选择和 codegen。
- **``LowerTIRxCleanup``** 运行 ``LayoutApplier``：它把每个
  ``TileLayout`` 类型的 buffer 访问解析为具体的物理地址算术
  （``addr = data + elem_offset + layout.apply(coord)``），flatten buffer，并
  lower execution-scope id（``T.cta_id`` / ``T.thread_id`` / … →
  ``blockIdx`` / ``threadIdx`` via ``launch_thread``).

因此在 ``LowerTIRx`` 之后，module 就是普通 TIR：没有 tile primitive，没有
``TileLayout`` 间接层，scope id 已解析到 thread axis。

示例
----

来看一个一行的 scale kernel：

.. code-block:: python

    @T.prim_func
    def scale(A_ptr: T.handle, B_ptr: T.handle):
        A = T.match_buffer(A_ptr, (256,), "float32")
        B = T.match_buffer(B_ptr, (256,), "float32")
        T.device_entry(); bx = T.cta_id([1]); tx = T.thread_id([256])
        B[tx] = A[tx] * T.float32(2.0)

**经过 ``LowerTIRx`` 后**，scope id 变为真实的 thread axis，layout 也已应用
（``A_1`` / ``B_1`` 是 flatten 后的一维 view）：

.. code-block:: python

    with T.launch_thread("blockIdx.x", 1) as blockIdx_x:
        threadIdx_x = T.launch_thread("threadIdx.x", 256)
        bx: T.let = blockIdx_x
        tx: T.let = threadIdx_x
        B_1[threadIdx_x] = A_1[threadIdx_x] * T.float32(2.0)

**经过 ``SplitHostDevice`` + ``MakePackedAPI`` 后**，一个函数变成了两个：
一个 host launcher 和一个 device kernel：

.. code-block:: python

    @I.ir_module
    class Module:
        def main(...):          # host: packed-API launcher (computes the grid/block, launches)
            ...
        def scale_kernel(...):  # device: the __global__ body, run on the GPU

随后 CUDA backend 会把 ``scale_kernel`` 渲染为 ``__global__`` 函数
(``B_ptr[threadIdx.x] = A_ptr[threadIdx.x] * 2.0f``).

自行复现
--------

你可以手动运行管线的任意前缀来检查某个阶段；这些文档里的 IR 片段就是这样生成的：

.. code-block:: python

    from tvm.tirx import transform as TT

    target = tvm.target.Target("cuda")
    mod = TT.BindTarget(target.with_host("llvm"))(tvm.IRModule({"main": scale}))
    mod = TT.LowerTIRx()(mod)         # tile primitives dispatched, layouts applied
    print(mod.script())               # inspect the lowered TIRx IR

或者编译整个 module 并读取生成的 CUDA：

.. code-block:: python

    exe = tvm.compile(tvm.IRModule({"main": scale}), target=target, tir_pipeline="tirx")
    print(exe.mod.imports[0].inspect_source())
