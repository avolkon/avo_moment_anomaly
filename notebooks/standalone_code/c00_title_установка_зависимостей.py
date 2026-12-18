# @title Установка MOMENT
# MOMENT в Colab не предустановлен, остальные библиотеки уже есть
import subprocess
import sys

_MOMENT_SPEC = (
    "git+https://github.com/moment-timeseries-foundation-model/"
    "moment.git@38f7310ad594100747ca2a8357e9c7ca7d323e0e"
)
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", _MOMENT_SPEC],
)