"""
run "pip install -e ." to setup
"""
from setuptools import setup, find_packages

# Function to read the requirements.txt file
def parse_requirements(filename):
    with open(filename, "r") as f:
        return f.read().splitlines()


setup(
    name="kernel-equiv-test",

    # Versions should comply with PEP440.  For a discussion on single-sourcing
    # the version across setup.py and the project code, see
    # https://packaging.python.org/en/latest/single_source_version.html
    version="1.0.0",

    # Choose your license
    license="MIT",

    # Project info
    author="Xing Liu",
    author_email="xingliu97@outlook.com",
    description="Kernel tests of equivalence",
    url="https://github.com/XingLLiu/kernel_equivalence_test",

    # What does your project relate to?
    keywords="hypothesis-test equivalence-test kernel-methods",

    # You can just specify the packages manually here if your project is
    # simple. Or you can use find_packages().
    packages=find_packages(include=["src"]),

    # See https://www.python.org/dev/peps/pep-0440/#version-specifiers
    python_requires=">= 3.9",

    # List run-time dependencies here.  These will be installed by pip when
    # your project is installed. For an analysis of "install_requires" vs pip's
    # requirements files see:
    # https://packaging.python.org/en/latest/requirements.html
    install_requires=parse_requirements("requirements.txt"),
)