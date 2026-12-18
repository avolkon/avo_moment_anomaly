# @title §1 — repro_control_randomness_collect_version
def control_randomness(seed: int) -> None:
    """Фиксирует генераторы random, numpy и torch/cudnn.

    Параметры:
        seed: целое значение seed.
    Возвращает:
        None.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    try:
        from momentfm.utils.utils import control_randomness as moment_control
        moment_control(seed)
    except (ImportError, AttributeError):
        pass

def collect_versions() -> dict[str, Any]:
    """Собирает версии ключевых пакетов и сведения о железе.

    Возвращает:
        Словарь с версиями и метаданными среды.
    """
    info: dict[str, Any] = {'python': platform.python_version(), 'platform': platform.platform()}
    for pkg in ('momentfm', 'torch', 'numpy', 'pandas', 'scikit-learn', 'transformers', 'scipy'):
        try:
            info[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            info[pkg] = None
    try:
        import torch
        info['cuda_available'] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info['cuda_device'] = torch.cuda.get_device_name(0)
            info['cuda_memory_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 1000000000.0, 2)
        else:
            info['cuda_device'] = None
    except ImportError:
        info['cuda_available'] = False
        info['cuda_device'] = None
    return info

def print_versions() -> dict[str, Any]:
    """Печатает версии и возвращает тот же словарь, что collect_versions.

    Возвращает:
        Словарь версий.
    """
    info = collect_versions()
    for key, val in info.items():
        print(f'{key}: {val}')
    return info

def fit_scaler(values: np.ndarray, fit_slice: slice) -> StandardScaler:
    """Обучает StandardScaler на fit-части ряда.

    Параметры:
        values: полный ряд.
        fit_slice: срез fit для fit scaler.
    Возвращает:
        Обученный StandardScaler.
    """
    scaler = StandardScaler()
    scaler.fit(values[fit_slice].reshape(-1, 1))
    return scaler

def transform_series(values: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Применяет scaler ко всему ряду и возвращает 1d массив.

    Параметры:
        values: исходный ряд.
        scaler: обученный scaler.
    Возвращает:
        Стандартизованный ряд float64.
    """
    return scaler.transform(values.reshape(-1, 1)).ravel().astype(np.float64)

def estimate_period_acf(x: np.ndarray, min_lag: int=10, max_lag: int | None=None) -> int:
    """Период = lag с максимальной ACF на [min_lag, max_lag].

    Правило зафиксировано в run_config (acf_argmax_band).
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    if max_lag is None:
        max_lag = min(n // 4, 5000)
    max_lag = max(min_lag + 1, max_lag)
    var = np.dot(x, x) / max(n, 1)
    if var < 1e-12:
        return min_lag
    best_lag = min_lag
    best_acf = -1.0
    for lag in range(min_lag, max_lag + 1):
        denom = var * (n - lag)
        if denom <= 0.0:
            continue
        acf = np.dot(x[:-lag], x[lag:]) / denom
        if acf > best_acf:
            best_acf = acf
            best_lag = lag
    return int(best_lag)
