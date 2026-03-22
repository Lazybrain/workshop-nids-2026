from setuptools import setup, find_packages

setup(
    name="nids-workshop",
    version="1.0.0",
    description="AI-Powered Network Intrusion Detection System — Workshop Prototype",
    author="Dr. Zineb Hidila",
    author_email="z.hidila@emsi.ma",
    url="https://github.com/zhidila/workshop-nids-2026",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "xgboost>=2.0.0",
        "torch>=2.1.0",
        "shap>=0.44.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "joblib>=1.3.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Security",
    ],
)
