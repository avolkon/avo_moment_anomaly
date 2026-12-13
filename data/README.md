# Данные проекта avo_moment_anomaly

## Источник
- **UCR Time Series Anomaly Archive 2021** (Hexagon ML / UCR, Wu & Keogh), страница: https://www.cs.ucr.edu/~eamonn/time_series_data_2018/
- Архив: https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip — 184 066 400 байт, Last-Modified 19.10.2021, sha256 `ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4`.
- Путь рядов внутри архива: `AnomalyDatasets_2021/UCR_TimeSeriesAnomalyDatasets2021/FilesAreInHere/UCR_Anomaly_FullData/`.
- Архив целиком больше 50 МБ и в репозиторий не кладётся; здесь лежат только 8 рядов, зафиксированных для проекта.

## Формат
- `<id>_UCR_Anomaly_<name>_<train_end>_<start>_<end>.txt` — один столбец значений без заголовка и меток (часть файлов архива записана в одну строку через пробелы, поэтому читать: `np.array(open(f).read().split(), dtype=float)`).
- Префикс `[0, train_end)` гарантированно без аномалий; в тестовой части ровно одна аномалия `[start, end]` (1-based, включительно). В проекте метки строятся как 0-based `[start − 1, end − 1]`.
- Частота дискретизации в архиве не указана.

## Файлы

| id | Ряд | Файл | Длина | train_end | Аномалия | Длина аномалии | Байт | sha256 |
|---|---|---|---|---|---|---|---|---|
| 198 | tiltAPB2 | `198_UCR_Anomaly_tiltAPB2_50000_124159_124985.txt` | 128 767 | 50 000 | 124159–124985 | 827 | 2 317 806 | `785831c0832145bddebcb774b0857e54f2a469a2377f82e2155740ef378c904b` |
| 199 | tiltAPB3 | `199_UCR_Anomaly_tiltAPB3_40000_114000_114370.txt` | 129 489 | 40 000 | 114000–114370 | 371 | 2 330 802 | `f24e6b28c762049c5e9a9293c167cfbf21cb72a2f7cf496ed517b554ebc35561` |
| 152 | PowerDemand1 | `152_UCR_Anomaly_PowerDemand1_9000_18485_18821.txt` | 29 931 | 9 000 | 18485–18821 | 337 | 538 758 | `8bccb2dd96d7de11d812c1fef381be4c59803adce17ad74109efe8984637970b` |
| 167 | gait1 | `167_UCR_Anomaly_gait1_20000_38500_38800.txt` | 65 000 | 20 000 | 38500–38800 | 301 | 1 170 000 | `8a98df950e36e1179bf58a81fd1dfcc40451efcf867578eb5f1d245e50dccaf1` |
| 195 | sel840mECG1 | `195_UCR_Anomaly_sel840mECG1_17000_51370_51740.txt` | 60 000 | 17 000 | 51370–51740 | 371 | 1 080 000 | `7c085ca51be5201a0d9f263e5d4a22b3330cfc24c4bb8f69beedbfa4461cf397` |
| 182 | qtdbSel1005V | `182_UCR_Anomaly_qtdbSel1005V_4000_12400_12800.txt` | 36 001 | 4 000 | 12400–12800 | 401 | 648 018 | `00c9a9de8701a2ad776478dde7f1dabd3d80342df1864cc29314218eb32caec4` |
| 209 | Fantasia | `209_UCR_Anomaly_Fantasia_19000_26970_27270.txt` | 92 000 | 19 000 | 26970–27270 | 301 | 1 656 000 | `750fbbbcae34ae70e3335c2368270b7f6490fccbf2e38002873f2db092f30b7c` |
| 163 | apneaecg2 | `163_UCR_Anomaly_apneaecg2_10000_20950_21100.txt` | 38 501 | 10 000 | 20950–21100 | 151 | 693 018 | `fd8bd6d5c60bac06a9a77906f4c5df27d8b12eb317410fc801be729a69e39cbb` |

Основной ряд — **198 tiltAPB2** (тот же, что в туториале MOMENT; значения совпадают с `data/198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out` из репозитория MOMENT, где добавлен столбец меток). Остальные 7 рядов — панель для статистического сравнения.

Служебные файлы:
- `ucr_selected_manifest.json` — длины, разметка, статистика и sha256 выбранных рядов.
- `ucr_index_all.csv` — разметка всех 250 рядов архива (id, имя, train_end, аномалия, длина).
- `download_data.py` — скачивание архива, проверка sha256, извлечение рядов и сверка: `python data/download_data.py` (или `--zip <путь>`, `--verify-only`).

## Colab
Публичные raw-ссылки: `https://raw.githubusercontent.com/avolkon/avo_moment_anomaly/main/data/ucr_anomaly/<файл>`; после загрузки сверять sha256 по манифесту.

## Вариант 2 (справочно, не используется)
ETTh1: https://github.com/zhouhaoyi/ETDataset (`ETT-small/ETTh1.csv`), загрузка в MOMENT через `InformerDataset(task_name="imputation")`.
