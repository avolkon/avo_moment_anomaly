"""Вспомогательные варианты раздела 7 (auxiliary, вне Холма и BB)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import STRIDE_EVAL
from src.event_metrics import event_precision_recall_f1
from src.metrics import adjbestf1
from src.moment_model import reconstruct_part
from src.scores import score_from_recon, threshold_from_val
from src.series_period import estimate_period_acf
from src.synthetic import values_with_synthetic_val
from src.vus_metrics import vus_backend_name, vus_pr, vus_roc
from src.windows import WindowDataset, stitch_scores


def _rolling_smooth(x: np.ndarray, window: int) -> np.ndarray:
    # Участок: логический блок (1).
    """Скользящее среднее с каузальным окном (только прошлое)."""
    # Начало кода функции _rolling_smooth.
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    for t in range(len(x)):
        seg = x[max(0, t - window + 1) : t + 1]
        out[t] = float(np.mean(seg))
    return out


def causal_mad_normalize(scores: np.ndarray, window: int) -> np.ndarray:
    # Участок: логический блок (1).
    """Каузальная нормализация: (s − median) / (1.4826·MAD)."""
    # Начало кода функции causal_mad_normalize.
    s = np.asarray(scores, dtype=np.float64)
    out = np.zeros_like(s)
    for t in range(len(s)):
        seg = s[max(0, t - window + 1) : t + 1]
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)))
        out[t] = (s[t] - med) / (1.4826 * mad + 1e-8)
    return out


def downsample_block(
    values: np.ndarray,
    labels: np.ndarray,
    factor: int,
) -> tuple[np.ndarray, np.ndarray]:
    # Участок: логический блок (1).
    """Даунсэмпл ×factor: среднее значений, метка блока = max."""
    # Проверка/шаг функции downsample_block.
    n = len(values) // factor * factor
    v = values[:n].reshape(-1, factor).mean(axis=1)
    lab = labels[:n].reshape(-1, factor).max(axis=1)
    return v, lab


def upsample_repeat(x: np.ndarray, factor: int, target_len: int) -> np.ndarray:
    # Участок: логический блок (1).
    """Разворачивает ряд повтором; хвост дополняется последним значением."""
    # Размерности: повтор каждого значения factor раз и подгонка длины.
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    # Проверки аргументов и краевые случаи длины
    if factor < 1:
        raise ValueError("factor должен быть >= 1")
    if target_len < 0:
        raise ValueError("target_len должен быть >= 0")
    if target_len == 0:
        return np.zeros(0, dtype=np.float64)
    if len(x) == 0:
        return np.zeros(target_len, dtype=np.float64)
    # Развёртывание и обрезка/дополнение до target_len.
    rep = np.repeat(x, factor)
    if len(rep) < target_len:
        tail = np.full(target_len - len(rep), rep[-1], dtype=np.float64)
        rep = np.concatenate([rep, tail])
    elif len(rep) > target_len:
        rep = rep[:target_len]
    assert (
        len(rep) == target_len
    ), f"upsample_repeat: {len(rep)} != {target_len}"
    return rep


def align_scores_to_length(
    scores: np.ndarray,
    target_len: int,
    fill: str = "last",
) -> np.ndarray:
    # Участок: логический блок (1).
    """Приводит score к длине меток (обрезка или дополнение хвоста)."""
    # Обрезка длинного ряда или паддинг хвоста константой.
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(s) == target_len:
        return s
    if len(s) > target_len:
        return s[:target_len].copy()
    if fill == "last":
        pad_val = float(s[-1]) if len(s) else 0.0
    elif fill == "zero":
        pad_val = 0.0
    else:
        # Неизвестный режим дополнения хвоста score.
        raise ValueError(f"unknown fill={fill}")
    out = np.concatenate(
        [s, np.full(target_len - len(s), pad_val, dtype=np.float64)]
    )
    assert len(out) == target_len
    return out


def assert_scores_match_labels(scores: np.ndarray, labels: np.ndarray) -> None:
    # Участок: логический блок (1).
    """Проверка длины score и меток."""
    # Начало кода функции assert_scores_match_labels.
    if len(scores) != len(labels):
        raise ValueError(
            "score and label must have the same length: "
            f"{len(scores)} vs {len(labels)}"
        )


def discord_scores(
    train: np.ndarray,
    test: np.ndarray,
    period: int,
    stride: int | None = None,
) -> np.ndarray:
    """Z-норм окон: расстояние до ближайшего соседа в train."""
    # Начало кода функции discord_scores.
    if stride is None:
        stride = max(1, period // 2)
    period = max(2, int(period))

    # Участок: логический блок (1).
    def _embed(series: np.ndarray) -> np.ndarray:
        # Участок: логический блок (1).
        """Векторизация подпоследовательностей с Z-нормировкой по окну."""
        # Начало кода функции _embed.
        vecs = []
        for start in range(0, len(series) - period + 1, stride):
            seg = series[start : start + period]
            seg = (seg - seg.mean()) / (seg.std() + 1e-8)
            vecs.append(seg)
        return np.stack(vecs, axis=0) if vecs else np.zeros((0, period))

    # Библиотека эталонных окон train и сканирование test
    lib = _embed(train)
    if lib.shape[0] == 0:
        return np.zeros(len(test), dtype=np.float64)
    scores = np.zeros(len(test), dtype=np.float64)
    # Сканирование test окнами period: максимум расстояния в сегменте.
    for t in range(len(test) - period + 1):
        seg = test[t : t + period]
        seg = (seg - seg.mean()) / (seg.std() + 1e-8)
        d = np.min(np.linalg.norm(lib - seg, axis=1))
        scores[t : t + period] = np.maximum(scores[t : t + period], d)
    if len(test) >= period:
        # Заполнение нулей медианой ненулевых расстояний.
        nz = scores[scores > 0]
        med = float(np.nanmedian(nz)) if np.any(scores > 0) else 0.0
        scores[scores == 0] = med
    return scores


def overlap_median_recon_scores(
    model,
    values: np.ndarray,
    labels: np.ndarray,
    part_slice: slice,
    stride: int,
    device: str,
    batch_size: int,
) -> np.ndarray:
    """Score SE при stride<512 и медиане реконструкций по точке."""
    # Начало кода функции overlap_median_recon_scores.
    from torch.utils.data import DataLoader

    # Батчевый инференс и медианное сшивание окон в точечный score
    ds = WindowDataset(values, labels, part_slice, stride)
    x = values[part_slice]
    length = len(x)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    recon_windows: list[np.ndarray] = []
    model.eval()
    import torch

    # Батчи окон: реконструкция и накопление одномерных профилей.
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 4:
                bx, input_mask, _, _ = batch
            else:
                bx, input_mask = batch[0], batch[1]
            bx = bx.to(device).float()
            input_mask = input_mask.to(device)
            out = model(x_enc=bx, input_mask=input_mask)
            rec = out.reconstruction.detach().cpu().numpy()
            for i in range(rec.shape[0]):
                recon_windows.append(rec[i, 0, :])
    # Сшивка окон в точечный score и SE относительно ряда.
    windows_arr = np.stack(recon_windows, axis=0)
    stitched = stitch_scores(windows_arr, ds.starts, length)
    assert len(stitched) == length
    se = score_from_recon(x, stitched, kind="se")
    assert len(se) == length
    return se


def adj_best_f1_random_median(
    y: np.ndarray,
    n_seeds: int,
    base_seed: int,
) -> float:
    # Участок: логический блок (1).
    """Медиана adjbestf1 по случайным score (uniform)."""
    # Начало кода функции adj_best_f1_random_median.
    n = len(y)
    vals = []
    for k in range(n_seeds):
        rng = np.random.default_rng(base_seed + k)
        s = rng.random(n)
        vals.append(adjbestf1(y, s))
    return float(np.median(vals))


def _aux_row(
    variant: str,
    method: str,
    metrics: dict,
    tau: float,
    extra: dict | None = None,
) -> dict:
    # Участок: логический блок (1).
    """Строка extended/working с role=auxiliary и базовыми полями."""
    # Словарь метрик и опциональные поля extra.
    row = {
        "variant": variant,
        "method": method,
        "role": "auxiliary",
        "tau": float(tau),
        **metrics,
    }
    if extra:
        row.update(extra)
    return row


def _write_group_csv(results_dir, group: str, rows: list[dict]) -> None:
    """Сохраняет extended_{group}.csv в каталог результатов."""
    # Проверка/шаг функции _write_group_csv.
    from pathlib import Path

    import pandas as pd

    Path(results_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        Path(results_dir) / f"extended_{group}.csv", index=False
    )


def _log_aux_error(
    results_dir,
    errors: list[dict],
    group: str,
    exc: BaseException,
) -> None:
    """Дописывает ошибку группы в aux_errors.json."""
    # Начало кода функции _log_aux_error.
    import json
    import traceback
    from pathlib import Path

    # Участок: логический блок (1).
    err = {
        "group": group,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }
    errors.append(err)
    # Единый JSON с накопленными ошибками групп auxiliary.
    path = Path(results_dir) / "aux_errors.json"
    payload = {
        "errors": errors,
        "failed_groups": sorted({e["group"] for e in errors}),
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_section7_auxiliary(
    values: np.ndarray,
    labels: np.ndarray,
    splits: dict,
    series_anomaly: tuple[int, int],
    model_zs,
    model_ft,
    device: str,
    batch_size: int,
    config: dict,
    panel_series_ids: list[int],
    evaluate_fn: Callable,
    results_dir,
    dry_run: bool = False,
) -> dict:
    """Считает вспомогательные варианты раздела 7 и working_point."""
    # Начало кода функции run_section7_auxiliary.
    import pandas as pd

    from src.pipeline_main import prepare_series_context

    # Параметры auxiliary из конфига и подготовка синтетического val
    aux_cfg = config.get("section7_auxiliary", {})
    min_lag = int(aux_cfg.get("acf_min_lag", 10))
    max_lag = int(aux_cfg.get("acf_max_lag", 5000))
    mad_w = int(aux_cfg.get("mad_window", 10 * 512))
    k_grid = list(aux_cfg.get("mad_k_grid", [3, 5, 7, 9]))
    n_rand = int(aux_cfg.get("random_adj_n_seeds", 20))
    ds_factor = int(aux_cfg.get("downsample_factor", 10))
    discord_ds = int(aux_cfg.get("discord_downsample", 10))
    overlap_stride = int(aux_cfg.get("overlap_stride", 128))

    # Срезы val/test и синтетический val для подбора порогов.
    val_sl, test_sl = splits["val"], splits["test"]
    test_y = labels[test_sl]
    seed = int(config.get("seed", 42))
    values_syn, val_y_syn = values_with_synthetic_val(
        values, val_sl, seed=seed
    )

    period = estimate_period_acf(values[splits["fit"]], min_lag, max_lag)

    # Участок: шаг auxiliary раздела 7 (1).
    working: List[dict] = []
    extended: Dict[str, List[dict]] = {
        "period_smooth": [],
        "mad_norm": [],
        "event_prf1": [],
        "adj_random": [],
        "vus": [],
        "downsample_x10": [],
        "discord": [],
        "overlap_stride128": [],
    }

    errors: list[dict] = []
    failed_groups: list[str] = []

    # Участок: шаг auxiliary раздела 7 (2).
    if dry_run:
        # Без модели: только пустые CSV working_point и extended.
        finalize_auxiliary_outputs(working, extended, results_dir)
        return {
            "working": pd.DataFrame(working),
            "extended": pd.DataFrame(),
            "failed_groups": failed_groups,
            "errors": errors,
        }

    # Датасеты окон val/test для базового SE (stride eval).
    val_ds = WindowDataset(values, labels, val_sl, STRIDE_EVAL)
    test_ds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)

    # Участок: шаг auxiliary раздела 7 (3).
    def safe_group(group: str, fn: Callable[[], None]) -> None:
        # Участок: логический блок (1).
        """Группа auxiliary: ошибки логируются без остановки прогона."""
        # Начало кода функции safe_group.
        try:
            fn()
            _write_group_csv(results_dir, group, extended[group])
        except Exception as exc:
            failed_groups.append(group)
            _log_aux_error(results_dir, errors, group, exc)
            print(f"section7_auxiliary FAILED group={group}: {exc}")

    base_by_method: dict[str, dict] = {}

    # Базовый SE по val-max для ZS и FT (reference для auxiliary)
    for method_tag, model in (
        # Пара модель+тег: реконструкция val/test и порог max на val.
        ("MOMENT_large_zero_shot", model_zs),
        ("MOMENT_large_head_ft", model_ft),
    ):
        val_recon = reconstruct_part(
            model, val_ds, batch_size=batch_size, device=device
        )
        test_recon = reconstruct_part(
            model, test_ds, batch_size=batch_size, device=device
        )
        val_se = score_from_recon(values[val_sl], val_recon, "se")
        test_se = score_from_recon(values[test_sl], test_recon, "se")
        # Порог по максимуму score на val (основной протокол SE).
        tau = threshold_from_val(val_se, "max")
        assert_scores_match_labels(test_se, test_y)
        base_m = evaluate_fn(test_y, test_se, tau)
        base_by_method[method_tag] = {
            "model": model,
            "val_se": val_se,
            "test_se": test_se,
            "tau": tau,
            "base_m": base_m,
        }
        row_ref = _aux_row(
            "reference_baseline_se_valmax", method_tag, base_m, tau
        )
        row_ref["metric_role"] = "baseline_se_valmax_main_protocol"
        working.append(row_ref)
        # Дублируем adj_best_f1/auc_pr как вспомогательный top1_argmax.
        working.append(
            _aux_row(
                "top1_argmax_pm100",
                method_tag,
                {
                    "ucr_hit": base_m.get("ucr_hit", 0),
                    "adj_best_f1": base_m["adj_best_f1"],
                    "auc_pr": base_m["auc_pr"],
                },
                tau,
            )
        )

    # Участок: шаг auxiliary раздела 7 (4).
    def _group_period_smooth() -> None:
        # Участок: логический блок (1).
        """Сглаживание score окном ACF-периода и новый порог."""
        # Окно сглаживания не меньше оценённого периода ряда.
        sm_w = max(3, period)
        # Порог и метрики на сглаженных val/test score
        for method_tag, dat in base_by_method.items():
            val_se, test_se = dat["val_se"], dat["test_se"]
            test_sm = _rolling_smooth(test_se, sm_w)
            assert_scores_match_labels(test_sm, test_y)
            tau_sm = threshold_from_val(_rolling_smooth(val_se, sm_w), "max")
            m_sm = evaluate_fn(test_y, test_sm, tau_sm)
            extended["period_smooth"].append(
                _aux_row(
                    "acf_period_smooth",
                    method_tag,
                    m_sm,
                    tau_sm,
                    {"smooth_window": sm_w, "period": period},
                )
            )

    safe_group("period_smooth", _group_period_smooth)

    # Участок: шаг auxiliary раздела 7 (5).
    def _group_mad_norm() -> None:
        # Участок: логический блок (1).
        """Каузальный MAD и подбор k по синтетическому val."""
        # MAD-норма и сетка k на синтетическом val для каждого метода.
        for method_tag, dat in base_by_method.items():
            model = dat["model"]
            test_se = dat["test_se"]
            test_mad = causal_mad_normalize(test_se, mad_w)
            assert_scores_match_labels(test_mad, test_y)
            values_syn_val_se = score_from_recon(
                values_syn[val_sl],
                reconstruct_part(
                    model,
                    WindowDataset(values_syn, labels, val_sl, STRIDE_EVAL),
                    batch_size=batch_size,
                    device=device,
                ),
                "se",
            )
            syn_mad = causal_mad_normalize(values_syn_val_se, mad_w)
            # Перебор k по F1 на синтетическом val с MAD-нормировкой
            best_k, best_f1 = k_grid[0], -1.0
            # Сохранение лучшего k и метрик на test с тем же k.
            for k in k_grid:
                pred = (syn_mad >= k).astype(np.int64)
                f1 = f1_score(val_y_syn, pred, zero_division=0)
                if f1 > best_f1:
                    best_f1, best_k = f1, k
            tau_m = float(best_k)
            m_mad = evaluate_fn(test_y, test_mad, tau_m)
            extended["mad_norm"].append(
                _aux_row(
                    "mad_causal",
                    method_tag,
                    m_mad,
                    tau_m,
                    {
                        "mad_window": mad_w,
                        "mad_k": best_k,
                        "mad_k_grid": k_grid,
                    },
                )
            )

    safe_group("mad_norm", _group_mad_norm)

    # Участок: шаг auxiliary раздела 7 (6).
    def _group_event_prf1() -> None:
        # Участок: логический блок (1).
        """Событийные precision/recall/F1 при базовом tau."""
        # Событийные метрики при фиксированном tau с val-max.
        for method_tag, dat in base_by_method.items():
            test_se, tau, base_m = dat["test_se"], dat["tau"], dat["base_m"]
            ev = event_precision_recall_f1(test_y, test_se, tau)
            m_ev = {**base_m, **ev}
            extended["event_prf1"].append(
                _aux_row("event_prf1", method_tag, m_ev, tau)
            )

    safe_group("event_prf1", _group_event_prf1)

    # Участок: шаг auxiliary раздела 7 (7).
    def _group_adj_random() -> None:
        # Участок: логический блок (1).
        """Сравнение adj_best_f1 с медианой по случайным score."""
        # Случайные uniform score как нижняя оценка adj_best_f1.
        for method_tag, dat in base_by_method.items():
            adj_rand = adj_best_f1_random_median(test_y, n_rand, seed)
            extended["adj_random"].append(
                {
                    "variant": "adj_best_f1_random_median",
                    "method": method_tag,
                    "role": "auxiliary",
                    "adj_best_f1_random_median": adj_rand,
                    "n_seeds": n_rand,
                    "adj_best_f1": dat["base_m"]["adj_best_f1"],
                }
            )

    safe_group("adj_random", _group_adj_random)

    # Участок: шаг auxiliary раздела 7 (8).
    def _group_vus() -> None:
        # Участок: логический блок (1).
        """Метрики VUS-ROC и VUS-PR на test score."""
        # Интегральные VUS-метрики по непрерывному score на test.
        for method_tag, dat in base_by_method.items():
            test_se = dat["test_se"]
            v_roc = vus_roc(test_y, test_se)
            v_pr = vus_pr(test_y, test_se)
            # Строка extended с VUS и adj_best_f1 основного протокола.
            extended["vus"].append(
                {
                    "variant": "vus_range_auc",
                    "method": method_tag,
                    "role": "auxiliary",
                    "vus_roc": v_roc,
                    "vus_pr": v_pr,
                    "vus_backend": vus_backend_name(),
                    "adj_best_f1": dat["base_m"]["adj_best_f1"],
                }
            )

    safe_group("vus", _group_vus)

    # Участок: шаг auxiliary раздела 7 (9).
    def _group_overlap_stride128() -> None:
        # Участок: логический блок (1).
        """Перекрывающиеся окна со stride=128 и медианная реконструкция."""
        # Мелкий stride: медиана реконструкций на val и test.
        for method_tag, dat in base_by_method.items():
            model = dat["model"]
            # Пересчёт score на val/test с мелким stride и порог val-max
            test_ov = overlap_median_recon_scores(
                model,
                values,
                labels,
                test_sl,
                overlap_stride,
                device,
                batch_size,
            )
            val_ov = overlap_median_recon_scores(
                model,
                values,
                labels,
                val_sl,
                overlap_stride,
                device,
                batch_size,
            )
            assert_scores_match_labels(test_ov, test_y)
            tau_ov = threshold_from_val(val_ov, "max")
            m_ov = evaluate_fn(test_y, test_ov, tau_ov)
            extended["overlap_stride128"].append(
                _aux_row(
                    "overlap_median_recon",
                    method_tag,
                    m_ov,
                    tau_ov,
                    {"stride": overlap_stride},
                )
            )

    safe_group("overlap_stride128", _group_overlap_stride128)

    # Промежуточное сохранение working_point до тяжёлых групп.
    pd.DataFrame(working).to_csv(
        Path(results_dir) / "working_point.csv", index=False
    )

    # Участок: шаг auxiliary раздела 7 (10).
    def _group_downsample_x10() -> None:
        # Участок: логический блок (1).
        """Даунсэмпл ×10, ZS SE и апсэмпл score на исходную длину test."""
        # Ряд ×10 короче: пересчёт сплитов и zero-shot SE на test.
        v_ds, lab_ds = downsample_block(values, labels, ds_factor)
        # Срезы fit/val/test в координатах даунсэмплированного ряда
        fit_stop = splits["fit"].stop // ds_factor
        val_stop = splits["val"].stop // ds_factor
        test_start = splits["test"].start // ds_factor
        splits_ds = {
            "fit": slice(0, fit_stop),
            "val": slice(fit_stop, val_stop),
            "test": slice(test_start, len(v_ds)),
        }
        zs_ds = WindowDataset(v_ds, lab_ds, splits_ds["test"], STRIDE_EVAL)
        recon_ds = reconstruct_part(
            model_zs, zs_ds, batch_size=batch_size, device=device
        )
        se_ds = score_from_recon(v_ds[splits_ds["test"]], recon_ds, "se")
        # Порог val-max на даунсэмплированном val.
        tau_ds = threshold_from_val(
            score_from_recon(
                v_ds[splits_ds["val"]],
                reconstruct_part(
                    model_zs,
                    WindowDataset(v_ds, lab_ds, splits_ds["val"], STRIDE_EVAL),
                    batch_size=batch_size,
                    device=device,
                ),
                "se",
            ),
            "max",
        )
        # Апсэмпл score на исходную длину test и оценка метрик.
        se_up = upsample_repeat(se_ds, ds_factor, len(test_y))
        assert_scores_match_labels(se_up, test_y)
        m_ds = evaluate_fn(test_y, se_up, tau_ds)
        extended["downsample_x10"].append(
            _aux_row(
                "downsample_x10_zs_paper",
                "MOMENT_large_zero_shot",
                m_ds,
                tau_ds,
                {"factor": ds_factor},
            )
        )

    safe_group("downsample_x10", _group_downsample_x10)

    # Участок: шаг auxiliary раздела 7 (11).
    def _group_discord() -> None:
        # Участок: логический блок (1).
        """Discord NN на даунсэмпле: ряд 198 и панель."""
        # Эталон discord на ряде 198 в координатах даунсэмпла.
        train_raw = values[splits["fit"]]
        test_raw = values[test_sl]
        tr_ds, _ = downsample_block(
            train_raw, labels[splits["fit"]], discord_ds
        )
        te_ds, _ = downsample_block(test_raw, test_y, discord_ds)
        period_d = estimate_period_acf(
            tr_ds, min_lag, min(max_lag, len(tr_ds) // 4)
        )
        # Discord-score на даунсэмпле и выравнивание на длину test.
        disc = discord_scores(tr_ds, te_ds, period_d)
        disc_full = align_scores_to_length(disc, len(test_y), fill="last")
        assert_scores_match_labels(disc_full, test_y)
        tau_d = threshold_from_val(disc_full, "max")
        m_disc = evaluate_fn(test_y, disc_full, tau_d)
        extended["discord"].append(
            _aux_row(
                "discord_nn",
                "B_discord_reference",
                m_disc,
                tau_d,
                {
                    "series_id": 198,
                    "period": period_d,
                    "downsample": discord_ds,
                },
            )
        )
        # Те же шаги для остальных рядов панели (кроме эталона 198)
        # Панель: discord на каждом ряде кроме уже обработанного 198.
        for uid in panel_series_ids:
            if int(uid) == 198:
                continue
            pctx = prepare_series_context(uid, main_series=False)
            pv, plab, ps = pctx["values"], pctx["labels"], pctx["splits"]
            tr_d, _ = downsample_block(
                pv[ps["fit"]], plab[ps["fit"]], discord_ds
            )
            te_d, _ = downsample_block(
                pv[ps["test"]], plab[ps["test"]], discord_ds
            )
            per = estimate_period_acf(
                tr_d, min_lag, min(max_lag, len(tr_d) // 4)
            )
            dsc = discord_scores(tr_d, te_d, per)
            te_y = plab[ps["test"]]
            sc = align_scores_to_length(dsc, len(te_y), fill="last")
            assert_scores_match_labels(sc, te_y)
            tau_p = threshold_from_val(sc, "max")
            # Метрики discord на test панельного ряда (auxiliary).
            m_p = evaluate_fn(te_y, sc, tau_p)
            extended["discord"].append(
                _aux_row(
                    "discord_nn",
                    f"panel_{uid}",
                    m_p,
                    tau_p,
                    {
                        "series_id": uid,
                        "period": per,
                        "downsample": discord_ds,
                    },
                )
            )

    safe_group("discord", _group_discord)

    # Сводный extended_auxiliary.csv и финальный working_point.
    ext_df = finalize_auxiliary_outputs(working, extended, results_dir)
    if failed_groups:
        print("section7_auxiliary FAILED groups:", ", ".join(failed_groups))
    return {
        "working": pd.DataFrame(working),
        "extended": ext_df,
        "failed_groups": failed_groups,
        "errors": errors,
    }


def enrich_working_point_section7(
    results_dir,
    selected_rows: list[dict],
) -> None:
    """Добавляет выбранную рабочую точку раздела 7 и подписи к baseline SE."""
    # Начало кода функции enrich_working_point_section7.
    import pandas as pd

    # Участок: логический блок (1).
    path = Path(results_dir) / "working_point.csv"
    if not path.exists():
        return
    # Подписи metric_role и строки выбранной рабочей точки раздела 7
    wp = pd.read_csv(path)
    if "metric_role" not in wp.columns:
        wp["metric_role"] = "auxiliary"
    # Подписи baseline SE и top1 для читаемости working_point.
    wp.loc[wp["variant"] == "reference_baseline_se_valmax", "metric_role"] = (
        "baseline_se_valmax_main_protocol"
    )
    wp.loc[wp["variant"] == "top1_argmax_pm100", "metric_role"] = (
        "auxiliary_top1_ucr"
    )
    # Строки первичного выбора раздела 7 из extended_selected.
    extras = []
    for row in selected_rows:
        extras.append(
            {
                "variant": "section7_selected_working_point",
                "method": row.get("method"),
                "role": "working_point_section7",
                "metric_role": "primary_section7_selection",
                "score_kind": row.get("score_kind"),
                "threshold_rule": row.get("threshold_rule"),
                "tau": row.get("tau"),
                "adj_best_f1": row.get("adj_best_f1"),
                "auc_pr": row.get("auc_pr"),
                "auc_roc": row.get("auc_roc"),
                "precision": row.get("precision"),
                "recall": row.get("recall"),
                "f1": row.get("f1"),
                "ucr_hit": row.get("ucr_hit"),
                "selection_ref": "extended_selected.csv",
            }
        )
    if extras:
        wp = pd.concat([wp, pd.DataFrame(extras)], ignore_index=True)
    wp.to_csv(path, index=False)


def finalize_auxiliary_outputs(
    working: list[dict],
    extended: dict[str, list[dict]],
    results_dir,
) -> "pd.DataFrame":
    """Сводный extended_auxiliary.csv и обновление working_point."""
    # Начало кода функции finalize_auxiliary_outputs.
    from pathlib import Path

    import pandas as pd

    # Участок: логический блок (1).
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(working).to_csv(
        results_dir / "working_point.csv", index=False
    )
    # Развёртка словаря групп в плоский extended_auxiliary.
    ext_rows: List[dict] = []
    for key, rows in extended.items():
        for r in rows:
            row = dict(r)
            row["aux_group"] = key
            ext_rows.append(row)
    ext = pd.DataFrame(ext_rows)
    ext.to_csv(results_dir / "extended_auxiliary.csv", index=False)
    return ext
