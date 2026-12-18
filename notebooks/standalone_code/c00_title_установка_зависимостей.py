# @title Установка зависимостей
# @title Установка зависимостей
import os
import subprocess
import sys
if os.environ.get("STANDALONE_SKIP_PIP", "0") in ("1", "true"):
    print("STANDALONE_SKIP_PIP: пропуск pip")
else:
    pkgs = [
        "torch==2.5.1",
        "numpy==1.26.4",
        "pandas==2.2.3",
        "scikit-learn==1.5.2",
        "scipy==1.14.1",
        "matplotlib==3.9.2",
        "tqdm==4.67.1",
        "transformers==4.46.3",
        "huggingface-hub==0.26.2",
        (
            "git+https://github.com/moment-timeseries-foundation-model/"
            f"moment.git@38f7310ad594100747ca2a8357e9c7ca7d323e0e"
        ),
    ]
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", *pkgs]
    )
