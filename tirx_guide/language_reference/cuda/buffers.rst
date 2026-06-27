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

Buffer 与内存
=============

参数 buffer 用 ``T.match_buffer`` 绑定；scratch buffer 在函数 body 中通过下面两种
声明 API 之一创建。用 ``A[i, j]`` 索引 buffer，用 ``A[m0:m0+BM, 0:BK]`` 切片
（一个 ``BufferRegion``），并用 ``A.ptr_to([i, j])`` 取得指针，或用 ``A.data``
取得原始 data pointer。

声明 buffer
-----------

创建 buffer 有两个基础 API：

- ``T.alloc_buffer(shape, dtype, scope=..., ...)`` — **分配新的 storage**
  （发出一个 ``AllocBuffer`` node）并返回 ``Buffer``。``T.alloc_shared`` /
  ``T.alloc_local`` 只是带有 ``scope="shared"`` / ``scope="local"`` 的
  ``alloc_buffer``。
- ``T.decl_buffer(shape, dtype, data=..., ...)`` — 在已有指针 ``data`` 上
  **声明一个 view** （不分配）；用于 alias 或 reinterpret storage，例如 pool 的
  子区域或 tensor-memory address。当 ``data=None`` 时，它会像 ``alloc_buffer``
  一样分配。

buffer 的 ``data`` 指针是不可变的 ``Var``（``alloc_buffer`` 会定义它；
``decl_buffer`` 接收它）。如果要用 pointer *expression* 支撑 buffer，需要先绑定
它，见 :doc:`data_types`。

两者共享同一种 descriptor；最重要的参数如下：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 参数
     - 含义
   * - ``dtype``
     - 元素类型，例如 ``"float32"``、``"float16"``、``"float4_e2m1fn"`` 等
   * - ``shape``
     - 逻辑 shape（extent 元组）
   * - ``layout``
     - 物理映射（:ref:`TileLayout <chap_tirx_layout_api>`）；``"default"`` =
       dense row-major
   * - ``elem_offset`` / ``allocated_addr``
     - ``elem_offset``（或 ``byte_offset``）把 *view* 放在 ``data`` 内的某个偏移；
       ``allocated_addr`` 携带预先分配的地址（tensor memory）
   * - ``align``
     - data pointer 的对齐，单位是 byte

``scope`` 参数选择 memory space：

.. list-table::
   :header-rows: 1
   :widths: 26 22 52

   * - Scope
     - 简写
     - 内存
   * - ``"global"``
     - (default)
     - device global memory
   * - ``"shared"``
     - ``T.alloc_shared``
     - static shared memory（``__shared__``）
   * - ``"shared.dyn"``
     - (pool)
     - dynamic shared memory（pooled，见下文）
   * - ``"local"``
     - ``T.alloc_local``
     - per-thread register
   * - ``"tmem"``
     - (TMEM pool)
     - Blackwell tensor memory（见下文）

.. code-block:: python

    A = T.match_buffer(A_ptr, (M, K), "float16", align=16)   # parameter buffer
    As = T.alloc_shared((BM, BK), "float16")                 # new shared tile
    acc = T.alloc_local((4,), "float32")                     # register accumulator
    view = T.decl_buffer((BM, BK), "float16", data=As.data)  # a view over As

**基于 ptr 的 buffer 只是指针上的 metadata。** 对任意 non-tmem buffer，声明就是
一个指针加一个 layout，索引会解析为地址::

    addr(buffer[coord]) = buffer.data + elem_offset + layout.apply(coord, shape=shape)["m"]

（``layout.apply`` 返回 per-axis mapping；其中 ``"m"`` 分量就是 element offset。）
因此，*同一个* 逻辑访问会纯粹根据 buffer metadata 编译成不同的地址算术。
在一个 4×8 区域上写 ``B[i, j] = A[i, j] + 1``，若 ``B`` 用四种方式声明：

.. code-block:: python

    from tvm.tirx.layout import TileLayout, S

    B = T.match_buffer(p, (4, 8), "float32")                                       # row-major
    B = T.match_buffer(p, (4, 8), "float32", layout=TileLayout(S[(4, 8):(1, 4)]))  # column-major
    B = T.match_buffer(p, (4, 8), "float32", elem_offset=64)                       # shifted view
    B = T.match_buffer(p, (4, 8), "float32", layout=TileLayout(S[(4, 8):(16, 1)])) # row stride 16

每种都会让 ``B[i, j]`` 在生成的 CUDA 中 lower 为不同索引（``A[i, j]`` load
仍然是 ``i*8 + j``，只有 ``B`` 的 metadata 改变了）：

.. code-block:: c++

    B_ptr[((i * 8) + j)]        = ...;   // row-major:        i*8 + j
    B_ptr[((j * 4) + i)]        = ...;   // column-major:     j*4 + i
    B_ptr[(((i * 8) + j) + 64)] = ...;   // elem_offset=64:   i*8 + j + 64
    B_ptr[((i * 16) + j)]       = ...;   // row stride 16:    i*16 + j

Shared memory
-------------

Shared memory 有两种形式：**static**（compile time 固定）和 **dynamic**
（launch 时确定大小），另有一个 pool helper 用来管理 dynamic 情况。

Static
~~~~~~

最简单的 shared buffer 是 **static** buffer：``T.alloc_shared``（即
``scope="shared"``），大小在 compile time 确定。先把数据 stage 进去，用
``cta_sync`` 让整个 block 看到写入，然后再读回：

.. code-block:: python

    @T.prim_func
    def smem_demo(A_ptr: T.handle, B_ptr: T.handle):
        A = T.match_buffer(A_ptr, (128,), "float32")
        B = T.match_buffer(B_ptr, (128,), "float32")
        T.device_entry()
        bx = T.cta_id([1])
        tx = T.thread_id([128])
        sm = T.alloc_shared((128,), "float32")   # static shared memory
        sm[tx] = A[tx]
        T.cuda.cta_sync()
        B[tx] = sm[tx] * T.float32(2.0)

它会 lower 为普通 ``__shared__`` 数组（生成的 CUDA，省略样板代码）：

.. code-block:: c++

    extern "C" __global__ void __launch_bounds__(128)
    smem_demo_kernel(float* __restrict__ A_ptr, float* __restrict__ B_ptr) {
      int tx = ((int)threadIdx.x);
      __shared__ alignas(64) float sm_ptr[128];      // T.alloc_shared
      sm_ptr[tx] = A_ptr[tx];
      __syncthreads();                               // T.cuda.cta_sync()
      B_ptr[tx] = sm_ptr[tx] * 2.0f;
    }

Dynamic
~~~~~~~

**Dynamic** shared memory（``scope="shared.dyn"``）的大小按 launch 决定
（``sharedMemBytes`` launch 参数），而不是在 compile time 确定。一个 kernel
**只能有一个** dynamic-shared allocation，即 *arena*。因此你只分配一次，然后
把每个 buffer ``decl`` 成指向它的 view：使用 ``T.decl_buffer``，令 ``data=``
为 arena pointer，并给出 ``elem_offset``：

.. code-block:: python

    arena = T.alloc_buffer((128,), "float32", scope="shared.dyn")   # the one arena
    As = T.decl_buffer((64,), "float32", data=arena.data, scope="shared.dyn")                 # offset 0
    Bs = T.decl_buffer((64,), "float32", data=arena.data, elem_offset=64, scope="shared.dyn") # offset 64
    As[tx] = A[tx]
    Bs[tx] = B[tx]
    T.cuda.cta_sync()
    C[tx] = As[tx] + Bs[tx]

两个 view 共享同一个 ``extern __shared__`` arena（生成的 CUDA，省略样板代码；
为清晰起见 arena 命名为 ``smem``）：

.. code-block:: c++

    extern __shared__ __align__(64) float smem[];   // the one dynamic-shared arena
    smem[tx]      = A_ptr[tx];                       // As — view at offset 0
    smem[tx + 64] = B_ptr[tx];                       // Bs — view at offset 64
    __syncthreads();
    C_ptr[tx] = smem[tx] + smem[tx + 64];

（两次单独的 ``alloc_buffer(scope="shared.dyn")`` 调用是错误的，*只允许一次
dynamic shared memory allocation*。）因此 static shared memory 在 compile time
确定大小（``__shared__ T x[N];``）；dynamic shared memory 则是这个 launch-sized
arena，内部按 offset 声明 view。

.. note::

   **TVM 如何标注 dynamic-shared 大小。** arena 的大小在 compile time 已知
   （这里 ``128`` 个 float = ``512`` byte）。lowering 期间，TVM 会把
   ``"tirx.use_dyn_shared_memory"`` tag 追加到 device kernel 的
   ``tirx.kernel_launch_params``，host launcher 会计算总 byte 数，并把它作为
   最后一个 launch argument 传入：

   .. code-block:: python

       # device kernel attribute:
       "tirx.kernel_launch_params": ["blockIdx.x", "threadIdx.x", "tirx.use_dyn_shared_memory"]

       # host-side launch call  (..., gridDim.x, blockDim.x, dyn_shared_bytes):
       T.call_packed("dyn_kernel", A.data, B.data, C.data, 1, 64, 512)

   运行时，这个 ``512`` 会成为 ``cuLaunchKernelEx`` 调用中的
   ``config.sharedMemBytes``。你永远不需要手动设置它，它由 ``shared.dyn``
   allocation 的大小推导出来。

Pool 语法糖
~~~~~~~~~~~

``T.SMEMPool`` 会自动处理 arena bookkeeping：它以 bump allocation 方式分配
offset，因此你不需要手写 ``decl`` view。除 ``alloc`` / ``commit`` 外，它还提供
per-buffer ``align=``、为你构造 MMA-compatible swizzle layout 的 ``alloc_mma``
helper，以及用于回退 cursor 并复用空间的 ``move_base_to``：

.. code-block:: python

    pool = T.SMEMPool()                          # bump allocator over shared.dyn
    As = pool.alloc((BM, BK), "float16", align=128)   # carve a tile
    Bs = pool.alloc((BK, BN), "float16", align=128)
    Cs = pool.alloc_mma((BM, BN), "float16")     # MMA-compatible, swizzle inferred
    pool.commit()                                 # finalize the pool's size
    # pool.move_base_to(offset) rewinds the cursor to reuse space

TMEM pool（见下文 `Tensor memory`_）构建在 ``SMEMPool`` 之上。

Registers
---------

Per-thread scratch 位于 register 中。使用 ``T.alloc_local(shape, dtype)``
（即 ``scope="local"``）分配：它是每个线程私有的，并会 lower 为保存在
register 中的 local array。

.. code-block:: python

    r = T.alloc_local((4,), "float32")   # per-thread register array
    for k in T.unroll(4):
        r[k] = A[tx, k]
    # ... compute on r[0..3] ...

.. code-block:: c++

    alignas(64) float r_ptr[4];          // per-thread, register-resident
    r_ptr[0] = A_ptr[tx * 4 + 0];
    r_ptr[1] = A_ptr[tx * 4 + 1];
    // ...

.. note::

   ``alignas(64)`` 是 *默认* buffer alignment：buffer 的 ``data_alignment``
   默认是 ``runtime::kAllocAlignment``（64 byte），CUDA codegen 会把它盖到每个
   allocation 上，包括这个对齐没有意义的 per-thread ``local`` array。对这些
   register-resident array 来说，它 **没有性能影响**：静态可解析索引的
   thread-local array 会被 nvcc/ptxas 提升到 register（scalar replacement of
   aggregates，SROA），因此它从不驻留在可寻址 local memory 中，对齐是 no-op。
   （若动态索引数组 spill 到 local memory，确实会带上这个过度对齐，但那是不常见
   情况。）register local 的这种过度对齐是一个已知粗糙边角，我们计划修复
   （对 ``local`` scope 使用 dtype 的自然对齐）。

Scalar
~~~~~~

scalar 只是一个 **单元素** register array。严格来说，你不需要单独的概念。你可以
分配一个 size-1 的 ``local`` buffer 并索引 ``[0]``：

.. code-block:: python

    phase = T.alloc_local((1,), "int32")   # 1-element register array
    phase[0] = 0
    while phase[0] < 4:
        acc = acc + A[tx, phase[0]]
        phase[0] += 1

但到处写 ``phase[0]`` 很笨重，所以 **scalar** 正是这件事的语法糖：一个可以
**按名字** 读写的单元素 register buffer：

.. code-block:: python

    phase: T.int32 = 0                 # mutable scalar (sugar for the above)
    while phase < 4:
        acc = acc + A[tx, phase]
        phase += 1

    s = T.local_scalar("int32")        # explicit form; assign by name (s = ..., not s[0])
    acc: T.float32 = 0.0               # a type-annotated assignment also makes one

二者不只是相似，它们会 parse 成 **结构完全相同的 TIRx**。语法糖完全在 parser
中解析：``phase: T.int32`` *就是* 那个单元素 ``local`` buffer，而 ``phase`` /
``phase += 1`` *就是* ``phase[0]`` / ``phase[0] += 1``。对这两个 kernel 执行
``tvm.ir.assert_structural_equal`` 会通过，printer 甚至会把显式的
``alloc_local`` + ``[0]`` 形式 **打印回** scalar 形式。因此 parsing 完成后，
二者没有任何区别。它们都会 lower 为同一个
``alignas(64) int phase_ptr[1];``；scalar 只是让你省掉 ``[0]``。
（``T.local_scalar`` / ``T.shared_scalar`` / ``T.alloc_scalar`` 会显式选择 scope。）

.. note::

   **为什么不用** ``Var``\ **？** TIRx ``Var`` 是 *不可变* 的：一个静态单次绑定
   （也就是下面 ``T.let`` 产生的东西）。scalar 需要 *可变*：你会在循环和
   accumulator 中重新赋值，因此它必须由一个可以反复 store 的单元素 buffer 支撑，
   而不是 ``Var``。

``let``
~~~~~~~

``T.let`` 绑定是 **不可变** 的：一个单独的 ``LetStmt`` （命名值，不是 buffer）。
它适合派生常量：

.. code-block:: python

    n: T.let = M * K               # immutable binding (LetStmt)
    half: T.let[T.int32] = N // 2  # ... with an explicit type

它会 lower 为 **普通 scalar C 变量**，不是 buffer（没有数组，也没有 ``[0]``）。
对于 ``half: T.let = m * 2``（其中 ``m`` 是 runtime 值）：

.. code-block:: c++

    int half = m * 2;     // the `let` -> a const-like local

由于这个值不可变，simplifier 可以自由传播它并做 CSE，因此在使用点你经常会看到
``m * 2`` 被直接替换进去（或通过 common-subexpression temporary 共享），而不是
引用 ``half``。

.. note::

   **为什么还需要不可变绑定？** 因为这个值不能改变，arithmetic analyzer 会把 var
   绑定到它（化简 ``LetStmt`` 时执行 ``analyzer.Bind(var, value)``），所以关于该值
   证明出的事实，例如常量边界、modular set（可整除性/对齐）、range，都会
   **传播到每个使用点**。这些信息会供给索引化简、bounds-check 消除以及
   alignment/vectorization 决策。*可变* scalar 是一次内存 load（``buf[0]``）：
   analyzer 不能假设它保持常量，因此这些性质都无法传递。``let`` 也是纯值：
   没有 allocation，可以自由 inline / substitute / CSE；而 scalar 是带有
   load/store 语义的单元素 buffer。

Tensor memory
-------------

Blackwell *tensor memory* 不是普通 scratch scope：它必须通过 warp-uniform 的
``T.ptx.tcgen05.alloc`` / ``tcgen05.dealloc`` intrinsic 显式保留和释放；每个
tensor 都是其中的一个 view，通过
``T.decl_buffer(..., scope="tmem", allocated_addr=<column>, layout=<tmem layout>)``
声明。``allocated_addr``（列偏移）是必需的，tensor-core dispatch 会断言它存在；
因此 ``T.alloc_buffer(scope="tmem")``（它 **不会** 设置该字段）不能工作。不同于
shared memory，tensor memory 不能直接寻址：它只能通过 ``tcgen05`` ``mma`` /
``ld`` / ``st`` / ``cp`` 读写。

手写时，一个 warp 把 allocation 发起到 shared slot 中；你把每个 tensor ``decl``
成某个列偏移处的 view；最后一个 warp 释放它：

.. code-block:: python

    addr = T.alloc_shared((1,), "uint32")             # slot for the allocated base
    if warp_id == alloc_warp:                         # tcgen05.alloc is warp-uniform
        T.ptx.tcgen05.alloc(T.address_of(addr), n_cols=512, cta_group=cta_group)
    acc = T.decl_buffer((CTA_M, 512), "float32", scope="tmem",
                        allocated_addr=0, layout=tmem_layout)   # view at column 0
    # ... use acc as a gemm_async / copy_async operand ...
    if warp_id == alloc_warp:
        T.ptx.tcgen05.relinquish_alloc_permit(cta_group=cta_group)
        T.ptx.tcgen05.dealloc(addr, n_cols=512, cta_group=cta_group)

你需要自己管理列偏移和 ``tmem_layout`` （datapath D/F layout）。这正是下面的 pool
会发出的序列。

Pool
~~~~

``T.TMEMPool`` 会封装这一切：warp-uniform alloc/dealloc、列方向 bump allocation，
以及 datapath layout：

.. code-block:: python

    tmem_addr = pool.alloc((1,), "uint32")          # pool = the kernel's smem pool
    tmem_pool = T.TMEMPool(pool, total_cols=512, cta_group=cta_group,
                           tmem_addr=tmem_addr)
    acc = tmem_pool.alloc((CTA_M, 512), "float32")  # allocated_addr set for you
    tmem_pool.commit()                               # emits tcgen05.alloc (one warp)
    # ... use acc ...
    tmem_pool.dealloc()                              # emits tcgen05.dealloc (one warp)

完整示例见第三部分的 GEMM kernel。

Buffer API
----------

``Buffer`` 是指针上的 metadata（见上文 *声明 buffer*），因此它的大多数方法都是
*compile-time* reshape/reinterpret，用来改变索引算术或给你一个指针；这些方法
本身不会发出 runtime op。常用方法如下：

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 方法
     - 含义
   * - ``B.data``
     - 原始 data pointer（一个 ``Var``）；打印为 ``B_ptr``
   * - ``B.ptr_to([i, j])``
     - 指向元素的 typed pointer（``address_of``）；打印为 ``&B_ptr[…]``
   * - ``B.vload([i], dtype="float32x4")`` / ``B.vstore([i], v)``
     - vectorized load/store；打印为 ``*(float4*)(B_ptr + …)``
   * - ``B.view(*shape, layout=…)``
     - 在新的 shape/layout 下 reinterpret 同一块 storage（无 copy）
   * - ``B.local(*shape, layout=…)``
     - ``local`` buffer 中调用线程私有的 register slice
   * - ``B.permute(*dims)``
     - 轴被置换后的 view（转置 layout）
   * - ``B.access_ptr(mask, …)``
     - masked access pointer（``tvm_access_ptr`` builtin），用于向 intrinsic
       传递 region

**Pointer：``ptr_to`` / ``data``。** ``ptr_to`` 用于把元素地址交给 intrinsic 或
inline function；``data`` 是 base pointer：

.. code-block:: python

    B[tx] = T.cuda.func_call("ld", A.ptr_to([tx]), source_code=SRC, return_type="float32")

.. code-block:: c++

    B_ptr[tx] = ld(&A_ptr[tx]);          // ptr_to([tx]) -> &A_ptr[tx];  A.data -> A_ptr

**Vectorized access：``vload`` / ``vstore``。** 把多个元素作为一次宽传输搬运
（另见 :doc:`data_types`）：

.. code-block:: python

    B.vstore([tx * 4], A.vload([tx * 4], dtype="float32x4"))

.. code-block:: c++

    *(float4*)(B_ptr + tx * 4) = *(float4*)(A_ptr + tx * 4);

**Reshape / reinterpret：``view`` / ``permute``。** 二者都是纯 metadata；
data pointer 不变，只有索引算术不同。``A.view(64, 4)`` 把 256 元素 buffer 看作
``64×4``；``A.permute(1, 0)`` 会转置轴：

.. code-block:: python

    A2 = A.view(64, 4);     y = A2[tx, 0] + A2[tx, 3]   # A2[tx, j] -> A_ptr[tx*4 + j]
    At = A.permute(1, 0);   z = At[i, j]                # At[i, j]  -> A_ptr[j*4 + i]

.. code-block:: c++

    A2_ptr[tx * 4]  /* +3 */                 // view: row-major 64x4 index
    At_ptr[(j * 4) + i]                       // permute: swapped strides

**Register：``local``。** 把 thread-axis ``local`` layout 分解为调用线程的 flat
register bundle（tile primitive 中广泛使用）：

.. code-block:: python

    R  = T.alloc_buffer((32, 8), "float32", scope="local", layout=TileLayout(S[(32, 8) : (1 @ laneid, 1)]))
    Rl = R.local(8)          # this lane's 8 registers

.. code-block:: c++

    alignas(64) float Rl_ptr[8];             // the lane's private registers
