# 《面向 MLSys 的现代 GPU 编程》一书的 Sphinx 配置。
# 已从 d2lbook 迁移到普通 Sphinx + MyST-Parser + sphinx-book-theme。
# 构建：sphinx-build -b html . _build/html

project = "面向 MLSys 的现代 GPU 编程"
author = "MLC Community"
copyright = "2026, MLC Community"
release = "0.0.1"
language = "zh_CN"

extensions = ["myst_parser", "sphinx_copybutton"]

# Markdown (MyST) 是主要源格式。
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"

myst_enable_extensions = [
    "dollarmath",   # $...$ 和 $$...$$ 数学公式
    "amsmath",      # LaTeX 环境
    "colon_fence",  # ::: 围栏
    "deflist",
]
myst_heading_anchors = 3   # 为 h1-h3 自动生成 slug 锚点

# 只有 toctree 可达的文档才是正文；排除其他文件，避免 Sphinx 对源码、构建产物和资源文件发出警告或尝试渲染。
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "README.md",
    "**/README.md",
    "_*.md",
    "**/_*.md",
    "setup.py",
    "tirx_tutorial",
    "references.bib",
    "img/scripts",
    ".git",
    ".github",
]

# --- HTML / theme ---
html_theme = "sphinx_book_theme"
html_title = project
html_logo = "static/mlc-logo-with-text-landscape.svg"
html_favicon = "static/mlc-favicon.ico"
html_static_path = ["static"]
# 交互式演示（自包含 HTML+CSS+JS）会原样复制到站点根目录，再通过 <iframe> 嵌入。
# 嵌入位置见 chapter_*。
html_extra_path = ["_extra"]
html_css_files = ["custom.css", "demo-embed.css"]
html_js_files = ["demo-embed.js"]
html_theme_options = {
    "show_navbar_depth": 1,
    "show_toc_level": 2,
    "home_page_in_toc": False,
    "use_download_button": False,
    "use_fullscreen_button": False,
}
