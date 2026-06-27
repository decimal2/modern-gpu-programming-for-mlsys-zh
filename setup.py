from setuptools import setup, find_packages
import tirx_tutorial

requirements = [
    'jupyter',
    'numpy',
    'matplotlib',
    'requests',
    'pandas',
    'sphinx==5.3.0',
    # 同时固定 sphinxcontrib-bibtex 和 pybtex：较新的 sphinxcontrib-bibtex
    # (>=2.6) 依赖私有符号 `_FakeEntryPoint`，而它只存在于 pybtex 0.24.x。
    # 版本不匹配会破坏 `import sphinxcontrib.bibtex`，d2lbook 总会通过
    # _build/rst/conf.py 触发该导入。
    'sphinxcontrib-bibtex<2.6',
    'pybtex<0.25',
]

setup(
    name='tirx-tutorial',
    version=tirx_tutorial.__version__,
    python_requires='>=3.10',
    author='MLC Community',
    description='面向 MLSys 的现代 GPU 编程',
    packages=find_packages(),
    zip_safe=True,
    install_requires=requirements,
)
