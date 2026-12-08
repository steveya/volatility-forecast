from setuptools import setup, find_packages

setup(
    name="volatility-forecast",
    version="0.1.0",
    author="Steve Yang",
    author_email="steveya@gmail.com",
    description="A package of volatility forecasting models",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/steveya/volatility-forecast",
    packages=find_packages(exclude=["tests", "tests.*"]),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    install_requires=[
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "xgboost>=1.5",
        "sktime",
        "duckdb",
        "joblib",
        "requests",
        "sqlalchemy",
        "pandas-market-calendars",
        "toolz",
        "python-dotenv",
        "PyYAML",
        "alphaforge @ git+https://github.com/steveya/alphaforge.git@b164e1b6417938fa395a7bcd0b10a46b54649d38",
    ],
    extras_require={
        "dev": ["pytest>=7.0"],
        "gpu": ["torch>=2.0"],
        "api": ["Flask", "APScheduler", "flasgger"],
    },
    entry_points={
        "console_scripts": [
            "volfcast=volatility_forecast.cli:main",
        ],
    },
)
