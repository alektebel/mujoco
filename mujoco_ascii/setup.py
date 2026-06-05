from setuptools import setup, find_packages

setup(
    name="mujoco_ascii",
    version="0.1.0",
    description="Render MuJoCo environments as ASCII/Unicode art in the terminal",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=["mujoco>=3.0", "numpy>=1.21"],
    extras_require={"dev": ["pytest"]},
)
