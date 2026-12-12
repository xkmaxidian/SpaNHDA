from setuptools import find_packages, setup

__lib_name__ = "SpaNHDA"
__lib_version__ = "1.0.0"
__description__ = "Interpretable histology-anchored integration for physic distant spatially multi-omics with unsupervised learning"
__url__ = "https://github.com/xkmaxidian/SpaNHDA"
__author__ = "Ruhao Liu"
__author_email__ = "lrh@hainanu.edu.cn"
__license__ = "MIT"

with open("requirements.txt", "r", encoding="utf-8") as f:
    __requires__ = f.read().splitlines()

with open("README.md", "r", encoding="utf-8") as f:
    __long_description__ = f.read()

setup(
    name=__lib_name__,
    version=__lib_version__,
    description=__description__,
    url=__url__,
    author=__author__,
    author_email=__author_email__,
    license=__license__,
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=__requires__,
    python_requires=">=3.10,<3.12",
    zip_safe=False,
    include_package_data=True,
    long_description=__long_description__,
    long_description_content_type="text/markdown"
)