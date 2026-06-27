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

控制流
======

控制流包括 ``if``、循环族和 ``while``，它们都会映射到直接对应的 CUDA。

if
--

Python ``if`` / ``else`` 会变成 CUDA ``if`` / ``else``。你可以用
thread/lane 比较来保护工作，或者用 ``T.ptx.elect_sync()`` 选出一个发起线程：

.. code-block:: python

    if tx < 128:
        A[tx] = A[tx] * T.float32(2.0)
    else:
        A[tx] = A[tx] + T.float32(1.0)

    if T.ptx.elect_sync():
        ...                              # one elected lane (e.g. to issue TMA/MMA)

.. code-block:: c++

    if (((int)threadIdx.x) < 128) {
      A_ptr[tx] = A_ptr[tx] * 2.0f;
    } else {
      A_ptr[tx] = A_ptr[tx] + 1.0f;
    }

对于表达式级选择（没有分支），使用 ``T.if_then_else(cond, a, b)``。它会
lower 为三元表达式，因此不会引入 control-flow divergence：

.. code-block:: c++

    O_ptr[tx] = (A_ptr[tx] > 0.0f) ? A_ptr[tx] : 0.0f;

Uniform 与 divergent 控制流
---------------------------

像 ``if tx < 128`` 这样的 per-thread guard 适合普通工作，但 **collective**
操作必须被其同步范围内的每个线程 *uniformly* 到达。

例如，``T.cuda.cta_sync()`` 映射到 ``__syncthreads()``，它要求 thread block
中的所有线程都到达。它绝不能放在线程或 warpgroup divergent 的分支中：如果放在
``if wg_id == 0:`` 内，其他 warpgroup 永远不会到达，kernel 将死锁。当只有一个
warpgroup 需要同步时，使用 warpgroup scope 的 ``T.cuda.warpgroup_sync(id)``
（见 :ref:`chap_gemm_advanced` 和 :doc:`threads_sync`）。

同样的注意事项也适用于 barrier setup。``mbarrier`` ``.init()`` 会 lower 为
single-thread guard（``if (threadIdx.x < 1)``）。如果把它嵌套在另一个
divergent 分支里，barrier 可能保持未初始化，从而导致未定义的 launch failure。

loop
----

循环有四种形式；普通 Python ``range`` 会变成 ``T.serial``：

- ``T.serial(n)`` — 顺序循环（ptxas 仍可能展开它）。
- ``T.unroll(n)`` — 完全展开（展开成直线语句）。
- ``T.vectorized(n)`` — vectorized 循环。
- ``T.grid(*extents)`` — 嵌套循环。

``break`` / ``continue`` 可以在循环中使用。

.. code-block:: python

    for i, j in T.grid(8, 8):
        B[i, j] = T.max(A[i, j], T.float32(0.0))

.. code-block:: c++

    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j)
        B_ptr[i * 8 + j] = max(A_ptr[i * 8 + j], 0.0f);

``T.unroll(4)`` 则会展开为四条直线语句，不再有循环。

while
-----

``while`` 循环会一直运行，直到条件为 false。请使用 mutable scalar counter
（见 :doc:`buffers`）：

.. code-block:: python

    i: T.int32 = 0
    while i < 64:
        A[i] = A[i] + T.float32(1.0)
        i += 1

它会 lower 为带 early-exit ``break`` 的 ``while (1)`` （counter 是一个单元素
register buffer）：

.. code-block:: c++

    int i_ptr[1];
    i_ptr[0] = 0;
    while (1) {
      if (!(i_ptr[0] < 64)) { break; }
      A_ptr[i_ptr[0]] = A_ptr[i_ptr[0]] + 1.0f;
      i_ptr[0] = i_ptr[0] + 1;
    }
