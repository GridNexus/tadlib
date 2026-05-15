# timm/setup.py
from setuptools import setup, find_packages

setup(
    name="timm",               # pip install timm
    version="0.4.12",           # 版本号随意
    packages=find_packages(),  # 自动发现 timm/ 下的所有包
    python_requires=">=3.9",   # 按需修改
    install_requires=[],       # 如果没有第三方依赖可留空
)