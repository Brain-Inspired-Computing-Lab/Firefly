from setuptools import find_packages, setup

setup(
    name="firefly-ssm",
    version="1.0.0",
    packages=find_packages(include=("firefly*", "data*")),
    description="Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="Si Yong Lee",
    author_email="siyong.lee@stonybrook.edu",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: Unix",
    ],
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "numpy",
        "scikit-learn",
        "natsort",
    ],
    extras_require={
        "spikingjelly": ["spikingjelly"],
        "dev": ["pytest"],
    },
)
