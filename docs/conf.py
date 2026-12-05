project = "SpaNHDA"
author = "SpaNHDA developers"

extensions = ["nbsphinx"]

html_theme = "sphinx_rtd_theme"

# 不在网页构建过程中运行模型
nbsphinx_execute = "never"

html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 4,
}
