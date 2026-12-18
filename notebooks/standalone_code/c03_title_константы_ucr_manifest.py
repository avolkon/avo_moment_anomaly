# @title Манифест данных: файлы рядов и контрольные хеши
# Имя файла UCR кодирует конец обучающей части и границы аномалии
_UCR_FNAME_RE = re.compile(
    r"^(\d+)_UCR_Anomaly_(.+?)_(\d+)_(\d+)_(\d+)\.txt$",
)
UCR_FILES = {
    198: (
        "198_UCR_Anomaly_tiltAPB2_50000_124159_124985.txt",
        "785831c0832145bddebcb774b0857e54f2a469a2377f82e2155740ef378c904b",
    ),
    199: (
        "199_UCR_Anomaly_tiltAPB3_40000_114000_114370.txt",
        "f24e6b28c762049c5e9a9293c167cfbf21cb72a2f7cf496ed517b554ebc35561",
    ),
    152: (
        "152_UCR_Anomaly_PowerDemand1_9000_18485_18821.txt",
        "8bccb2dd96d7de11d812c1fef381be4c59803adce17ad74109efe8984637970b",
    ),
    167: (
        "167_UCR_Anomaly_gait1_20000_38500_38800.txt",
        "8a98df950e36e1179bf58a81fd1dfcc40451efcf867578eb5f1d245e50dccaf1",
    ),
    195: (
        "195_UCR_Anomaly_sel840mECG1_17000_51370_51740.txt",
        "7c085ca51be5201a0d9f263e5d4a22b3330cfc24c4bb8f69beedbfa4461cf397",
    ),
    182: (
        "182_UCR_Anomaly_qtdbSel1005V_4000_12400_12800.txt",
        "00c9a9de8701a2ad776478dde7f1dabd3d80342df1864cc29314218eb32caec4",
    ),
    209: (
        "209_UCR_Anomaly_Fantasia_19000_26970_27270.txt",
        "750fbbbcae34ae70e3335c2368270b7f6490fccbf2e38002873f2db092f30b7c",
    ),
    163: (
        "163_UCR_Anomaly_apneaecg2_10000_20950_21100.txt",
        "fd8bd6d5c60bac06a9a77906f4c5df27d8b12eb317410fc801be729a69e39cbb",
    ),
}


def parse_ucr_filename(filename: str) -> dict[str, int | str]:
    """Разбирает имя txt UCR: train_end и границы аномалии (0-based).

    Параметры:
        filename: basename файла ряда.
    Возвращает:
        name, train_end, anomaly_start, anomaly_end.
    """
    match = _UCR_FNAME_RE.match(filename)
    if match is None:
        raise ValueError(f"Неверное имя файла UCR: {filename}")
    train_end = int(match.group(3))
    anomaly_start = int(match.group(4)) - 1
    anomaly_end = int(match.group(5)) - 1
    return {
        "name": match.group(2),
        "train_end": train_end,
        "anomaly_start": anomaly_start,
        "anomaly_end": anomaly_end,
    }


def ucr_manifest_entry(series_id: int) -> dict:
    """Запись манифеста для загрузки и проверки sha256 одного ряда."""
    filename, sha256_hex = UCR_FILES[series_id]
    meta = parse_ucr_filename(filename)
    return {
        "id": series_id,
        "file": filename,
        "sha256": sha256_hex,
        **meta,
    }


def iter_ucr_manifest_entries():
    """Все восемь рядов панели в порядке ключей UCR_FILES."""
    for series_id in UCR_FILES:
        yield ucr_manifest_entry(series_id)
