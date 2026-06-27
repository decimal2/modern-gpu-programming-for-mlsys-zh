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

Parser 工具
===========

有几个辅助工具会在 **parse time** （TVMScript 转换为 TIRx 时）生效，让你可以
内联 Python 计算出的值、抽出可复用片段，并打包 parser 侧状态。

``T.meta_var`` — 内联 Python 值
-------------------------------

``T.meta_var(x)`` 告诉 parser 把 ``x``（一个在 **Python** 中计算出的值）当作
compile-time *meta* 值，并直接内联到 IR 中，而不是把它解析为 script 变量。
这样可以避免一次性的 local，也能驱动元编程：对 meta 值执行普通 Python
``for`` 会在 parser 中展开。

.. code-block:: python

    n = T.meta_var(4)              # n is a Python int, inlined
    for j in range(n):            # unrolled at parse time
        acc[0] = acc[0] + A[tx, j]

``@T.inline`` — 内联函数
------------------------

``@T.inline`` 定义一个函数，其函数体会在 parsing 期间 **内联到每个调用点**，
生成代码中不会出现函数调用。它遵循 Python 的词法作用域（LEGB）和 late binding，
因此参数会遮蔽外层变量：

.. code-block:: python

    @T.inline
    def add_into(acc, x):
        acc[0] = acc[0] + x

    add_into(acc, A[tx, j])       # inlined -> acc[0] = acc[0] + A[tx, j]

``@T.meta_class`` — parser 侧状态对象
-------------------------------------

``@T.meta_class`` 标记一个普通 Python class，其 **实例是 parser meta value**：
它们的字段可以保存 buffer 和 scalar，因此你可以把相关 allocation 和状态打包到
一个对象中，并在 kernel body 中使用。

.. code-block:: python

    @T.meta_class
    class State:
        def __init__(self, smem):
            self.acc = T.alloc_local([1], "float32")
            self.buf = T.decl_buffer([64], "float16", smem, scope="shared.dyn")

    s = State(smem.data)
    s.acc[0] = T.float32(0.0)     # use its fields like ordinary buffers
    # ... s.buf[i] ...

这适合用于组织 kernel 的 pipeline state（barrier、accumulator、scratch view），
避免在 body 中传递大量分散的 local。

``T.constexpr``
---------------

``T.constexpr`` 标记 compile-time kernel 参数，由 ``@T.jit`` 的
``.specialize(...)`` 固化进去。详情见 :ref:`chap_tirx_primer`。
