# avo_moment_anomaly

Сессионный проект Яндекс Практикума «Решение продвинутых задач анализа временных рядов с помощью фундаментальной модели»: **обнаружение аномалий во временном ряде с foundation-моделью [MOMENT](https://moment-timeseries-foundation-model.github.io/)** в режиме реконструкции — zero-shot, обязательный файнтюнинг и сравнение с базовыми методами.

## Постановка
- **Данные:** [UCR Time Series Anomaly Archive 2021](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/), основной ряд `198_UCR_Anomaly_tiltAPB2` (давление в артерии, 128 767 точек, одна аномалия длиной 827 точек) и ещё 7 рядов для проверки устойчивости выводов.
- **Модель:** `AutonLab/MOMENT-1-large` (`momentfm`, `task_name="reconstruction"`), окно 512.
- **Score:** ошибка реконструкции по времени; порог выбирается только по validation-части.
- **Метрики:** adjusted best F1, AUC-PR, AUC-ROC, precision/recall/F1 при выбранном пороге.
- **Сравнение:** baseline (z-score, скользящее среднее, Isolation Forest) / zero-shot MOMENT / дообученный MOMENT, бутстрэп-ДИ и тест Вилкоксона при α = 0.05, сравнение способов построения score и порогов.

## Структура
```
data/            ряды UCR, манифест с sha256, скрипт загрузки (см. data/README.md)
notebooks/       ноутбук решения
results/         таблицы метрик и статистики
Разработка/      материалы проекта
```

## Запуск
Google Colab с GPU (T4 достаточно):
```bash
pip install "git+https://github.com/moment-timeseries-foundation-model/moment.git@38f7310ad594100747ca2a8357e9c7ca7d323e0e"
python data/download_data.py --verify-only
```
Затем открыть ноутбук из `notebooks/` и выполнить все ячейки.

## Лицензии
MOMENT — MIT (Auton Lab, CMU). Данные — UCR Time Series Anomaly Archive (Wu & Keogh, 2021), см. страницу архива.
