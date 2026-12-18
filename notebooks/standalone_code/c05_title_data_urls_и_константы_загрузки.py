# @title data: URLs и константы загрузки
ARCHIVE_URL = 'https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip'
ARCHIVE_MIRROR_URL = ARCHIVE_URL
ARCHIVE_SHA256 = 'ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4'
ZIP_INNER_PREFIX = 'AnomalyDatasets_2021/UCR_TimeSeriesAnomalyDatasets2021/FilesAreInHere/UCR_Anomaly_FullData/'
OUT_BASENAME = '198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out'
OUT_URL_PRIMARY = 'https://github.com/moment-timeseries-foundation-model/moment/raw/main/data/' + OUT_BASENAME
OUT_URL_MIRROR = f'https://raw.githubusercontent.com/moment-timeseries-foundation-model/moment/{MOMENT_COMMIT}/data/' + OUT_BASENAME
