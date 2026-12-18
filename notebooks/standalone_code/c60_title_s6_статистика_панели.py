# @title §6: парные тесты, Холм и вспомогательные сравнения по панели
def holm_correction(p_values: list[float], alpha: float = 0.05) -> list[float]:
    """Поправка Холма для семейства гипотез."""
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = np.array(p_values)[order]
    corrected = np.zeros(m, dtype=np.float64)
    for i, p in enumerate(sorted_p):
        corrected[i] = min(1.0, p * (m - i))
    for i in range(1, m):
        corrected[i] = max(corrected[i], corrected[i - 1])
    out = np.zeros(m)
    out[order] = corrected
    return [float(x) for x in out]


def bootstrap_mean_delta(
    deltas: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict[str, float]:
    """Бутстрэп 95% ДИ для среднего разности метрик по рядам."""
    rng = np.random.default_rng(seed)
    deltas = np.asarray(deltas, dtype=np.float64)
    mean_d = float(np.mean(deltas))
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(deltas, size=len(deltas), replace=True)
        boots.append(np.mean(sample))
    boots = np.asarray(boots)
    return {
        "delta": mean_d,
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def _ci_excludes_zero(ci_low: float, ci_high: float) -> bool:
    """True, если 95% ДИ не пересекает ноль (значимость дельты)."""
    return ci_low > 0 or ci_high < 0


def _paired_row(
    level: str,
    comp_name: str,
    metric: str,
    delta: np.ndarray,
    role: str,
    alpha: float,
    seed: int,
    holm_p: float | None = None,
) -> dict[str, Any]:
    """Одна строка significance с флагами значимости."""
    try:
        res = wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
        p = float(res.pvalue)
    except ValueError:
        p = float("nan")
    boot = bootstrap_mean_delta(delta, seed=seed)
    raw_sig = bool(
        not np.isnan(p)
        and p < alpha
        and _ci_excludes_zero(boot["ci_low"], boot["ci_high"])
    )
    row: dict[str, Any] = {
        "level": level,
        "comparison": comp_name,
        "metric": metric,
        "delta": boot["delta"],
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "p_value": p,
        "test": "wilcoxon",
        "n": len(delta),
        "role": role,
        "p_holm": holm_p,
        "significant_raw_005": raw_sig,
    }
    if role == "primary" and holm_p is not None:
        row["significant_005"] = bool(
            holm_p < alpha
            and _ci_excludes_zero(boot["ci_low"], boot["ci_high"])
        )
    else:
        row["significant_005"] = np.nan
    return row


