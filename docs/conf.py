project = 'SpaNHDA'
release = '1.0.0'
version = '1.0.0'

extensions = [
    'nbsphinx',
    'sphinx.ext.mathjax',
]

html_theme = 'sphinx_rtd_theme'

html_theme_options = {
    'display_version': True,
    'collapse_navigation': False,
    'sticky_navigation': True,
    'navigation_depth': 3,
    'includehidden': True,
    'titles_only': False,
}

nbsphinx_execute = 'never'
html_extra_path = ['redirect']
