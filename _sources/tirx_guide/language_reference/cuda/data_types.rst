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

数据类型与表达式
================

每个 TIRx 表达式都带有低层 **dtype** 和高层 **type**。

表达式 dtype
------------

``PrimExpr`` 的 ``.dtype`` 是它的 scalar（或 vector）元素类型，例如
``float32``、``float16``、``bfloat16``、``int32``、``uint8``、``bool``，
低精度的 ``float8_e4m3fn`` / ``float4_e2m1fn``，``handle``（指针），以及
``float32x4`` 这样的 vector 形式。每种都会打印为匹配的 CUDA 类型。下面分配了
几种 dtype 的 local 和 shared buffer，并展示一次 vectorized ``float32x4`` load/store：

.. code-block:: python

    @T.prim_func
    def dtypes(A_ptr: T.handle, O_ptr: T.handle):
        A = T.match_buffer(A_ptr, (256,), "float32")
        O = T.match_buffer(O_ptr, (256,), "float32")
        T.device_entry(); bx = T.cta_id([1]); tx = T.thread_id([64])
        f16  = T.alloc_local((1,), "float16")        # register scalars ...
        bf16 = T.alloc_local((1,), "bfloat16")
        i32  = T.alloc_local((1,), "int32")
        u8   = T.alloc_local((1,), "uint8")
        b1   = T.alloc_local((1,), "bool")
        sm   = T.alloc_shared((64,), "float16")      # ... and a shared tile
        v    = T.alloc_local((1,), "float32x4")      # a vector-dtype register (float4)
        v[0] = A.vload([tx * 4], dtype="float32x4")  # vectorized load
        O.vstore([tx * 4], v[0])                     # vectorized store
        # ... (use f16/bf16/i32/u8/b1/sm) ...

会 lower 为（生成的 CUDA，有删节）：

.. code-block:: c++

    half          f16_ptr[1];               // float16
    nv_bfloat16   bf16_ptr[1];              // bfloat16
    int           i32_ptr[1];               // int32
    uchar         u8_ptr[1];                // uint8
    signed char   b1_ptr[1];                // bool
    __shared__ alignas(64) half sm_ptr[64]; // shared float16
    float4        v_ptr[1];                 // float32x4  (vector)
    v_ptr[0]                  = *(float4*)(A_ptr + tx * 4);   // vectorized load
    *(float4*)(O_ptr + tx * 4) = v_ptr[0];                   // vectorized store

buffer 的 dtype 本身可以是 **vector type**：``T.alloc_local((1,), "float32x4")``
会直接声明一个 ``float4`` register（用 ``v[0]`` 索引它），随后
``float32x4`` ``vload`` / ``vstore`` 会把它作为一次 16-byte 访问搬运。
vector dtype 并不绑定到 ``vload``，任何 buffer 或 scalar 都可以携带它。

因此 dtype → CUDA 的映射是：

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - dtype → CUDA
     - dtype → CUDA
     - dtype → CUDA
   * - ``float32`` → ``float``
     - ``float16`` → ``half``
     - ``bfloat16`` → ``nv_bfloat16``
   * - ``int32`` → ``int``
     - ``uint8`` → ``uchar``
     - ``bool`` → ``signed char``
   * - ``float32x4`` → ``float4``
     - ``handle`` → ``T*`` (pointer)
     - (vector dtypes → CUDA vector types)

dtype 与 type
-------------

``dtype`` 是 *低层* 概念，说明“这些 bit 是什么”。除此之外，一个值还有高层
**type**：scalar 使用 ``PrimType(dtype)``，pointer 使用
``PointerType(PrimType(dtype), scope)``。大多数表达式都是 scalar
（``PrimType``）；类型系统主要在 **pointer** 上重要。

Pointer（``handle``）
----------------------

buffer 的 ``data``（即它的指针）是 pointer type 的 ``Var``，并且 **不可变**
（指针永远不会被重新赋值）。这决定了获取指针的方式：

- ``T.alloc_buffer(...)`` 分配 storage，**并且** 定义它的 ``data`` 指针。
- ``T.decl_buffer(..., data=ptr)`` 在已有指针 ``Var`` ``ptr`` 上声明 buffer。
- 如果要用 pointer **expression** 支撑 buffer，例如 ``T.ptx.map_shared_rank``
  （PTX ``mapa``）给出的另一个 cluster CTA 的 shared address，你必须先用
  ``PointerType`` 的 ``T.let`` 把该表达式绑定到 pointer ``Var``（``data`` 必须是
  ``Var``，不能是表达式）：

  .. code-block:: python

      from tvm.ir.type import PointerType, PrimType

      ptr: T.let[T.Var(name="ptr", dtype=PointerType(PrimType("uint64")))] = \
          T.reinterpret("handle", T.ptx.map_shared_rank(mbar.ptr_to([0]), 0))
      remote_mbar = T.decl_buffer([1], "uint64", data=ptr, scope="shared")
