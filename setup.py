from setuptools import setup, find_packages

setup(
    name="pm25_predictor",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "pandas",
        "numpy",
        "scikit-learn",
        "joblib"
    ],
    description="PM2.5 prediction package",
    author="Your Name",
    python_requires=">=3.8"
)
