"""Вспомогательные варианты раздела 7 (role=auxiliary, вне Холма и выбора BB)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import numpy as np
from sklearn.metrics import f1_score

from src.config import STRIDE_EVAL, STRIDE_FIT
from src.event_metrics import event_precision_recall_f1
from src.metrics import adjbestf1, evaluate_scores
from src.moment_model import reconstruct_part
from src.scores import score_from_recon, threshold_from_val
from src.series_period import estimate_period_acf
from src.synthetic import values_with_synthetic_val
from src.vus_metrics import vus_backend_name, vus_pr, vus_roc
from src.windows import WindowDataset, stitch_scores


def _rolling_smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Скользящее среднее с каузальным окном (только прошлое и текущая точка)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    for t in range(len(x)):
        seg = x[max(0, t - window + 1) : t + 1]
        out[t] = float(np.mean(seg))
    return out


def causal_mad_normalize(scores: np.ndarray, window: int) -> np.ndarray:
    """Каузальная нормализация: (s − median) / (1.4826·MAD)."""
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
    """Даунсэмпл ×factor: среднее значений, метка блока = max."""
    n = len(values) // factor * factor
    v = values[:n].reshape(-1, factor).mean(axis=1)
    lab = labels[:n].reshape(-1, factor).max(axis=1)
    return v, lab


def upsample_repeat(x: np.ndarray, factor: int, target_len: int) -> np.ndarray:
    """Разворачивает ряд повтором до target_len."""
    rep = np.repeat(x, factor)
    return rep[:target_len]


def discord_scores(
    train: np.ndarray,
    test: np.ndarray,
    period: int,
    stride: int | None = None,
) -> np.ndarray:
    """Z-норм подпоследовательности: расстояние до ближайшего соседа в train."""
    if stride is None:
        stride = max(1, period // 2)
    period = max(2, int(period))

    def _embed(series: np.ndarray) -> np.ndarray:
        vecs = []
        for start in range(0, len(series) - period + 1, stride):
            seg = series[start : start + period]
            seg = (seg - seg.mean()) / (seg.std() + 1e-8)
            vecs.append(seg)
        return np.stack(vecs, axis=0) if vecs else np.zeros((0, period))

    lib = _embed(train)
    if lib.shape[0] == 0:
        return np.zeros(len(test), dtype=np.float64)
    scores = np.zeros(len(test), dtype=np.float64)
    for t in range(len(test) - period + 1):
        seg = test[t : t + period]
        seg = (seg - seg.mean()) / (seg.std() + 1e-8)
        d = np.min(np.linalg.norm(lib - seg, axis=1))
        scores[t : t + period] = np.maximum(scores[t : t + period], d)
    if len(test) >= period:
        scores[scores == 0] = np.nanmedian(scores[scores > 0]) if np.any(scores > 0) else 0.0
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
    from torch.utils.data import DataLoader

    ds = WindowDataset(values, labels, part_slice, stride)
    x = values[part_slice]
    length = len(x)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    recon_windows: list[np.ndarray] = []
    model.eval()
    import torch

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
    windows_arr = np.stack(recon_windows, axis=0)
    stitched = stitch_scores(windows_arr, ds.starts, length)
    return score_from_recon(x, stitched, kind="se")


def adj_best_f1_random_median(
    y: np.ndarray,
    n_seeds: int,
    base_seed: int,
) -> float:
    """Медиана adjbestf1 по случайным score (uniform)."""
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
    dry_run: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Считает вспомогательные варианты раздела 7 и working_point."""
    import pandas as pd

    from src.pipeline_main import prepare_series_context

    aux_cfg = config.get("section7_auxiliary", {})
    min_lag = int(aux_cfg.get("acf_min_lag", 10))
    max_lag = int(aux_cfg.get("acf_max_lag", 5000))
    mad_w = int(aux_cfg.get("mad_window", 10 * 512))
    k_grid = list(aux_cfg.get("mad_k_grid", [3, 5, 7, 9]))
    n_rand = int(aux_cfg.get("random_adj_n_seeds", 20))
    ds_factor = int(aux_cfg.get("downsample_factor", 10))
    discord_ds = int(aux_cfg.get("discord_downsample", 10))
    overlap_stride = int(aux_cfg.get("overlap_stride", 128))

    val_sl, test_sl = splits["val"], splits["test"]
    test_y = labels[test_sl]
    seed = int(config.get("seed", 42))
    values_syn, val_y_syn = values_with_synthetic_val(values, val_sl, seed=seed)

    period = estimate_period_acf(values[splits["fit"]], min_lag, max_lag)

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

    if dry_run:
        wp = pd.DataFrame([{"variant": "dry_run", "role": "auxiliary"}])
        ext = pd.DataFrame([{"variant": "dry_run", "role": "auxiliary"}])
        return wp, ext

    val_ds = WindowDataset(values, labels, val_sl, STRIDE_EVAL)
    test_ds = WindowDataset(values, labels, test_sl, STRIDE_EVAL)

    for method_tag, model in (
        ("MOMENT_large_zero_shot", model_zs),
        ("MOMENT_large_head_ft", model_ft),
    ):
        val_recon = reconstruct_part(model, val_ds, batch_size=batch_size, device=device)
        test_recon = reconstruct_part(model, test_ds, batch_size=batch_size, device=device)
        val_se = score_from_recon(values[val_sl], val_recon, "se")
        test_se = score_from_recon(values[test_sl], test_recon, "se")
        tau = threshold_from_val(val_se, "max")
        base_m = evaluate_fn(test_y, test_se, tau)

        # 1) smooth by estimated period
        sm_w = max(3, period)
        test_sm = _rolling_smooth(test_se, sm_w)
        tau_sm = threshold_from_val(_rolling_smooth(val_se, sm_w), "max")
        m_sm = evaluate_fn(test_y, test_sm, tau_sm)
        extended["period_smooth"].append(
            _aux_row("acf_period_smooth", method_tag, m_sm, tau_sm, {"smooth_window": sm_w, "period": period})
        )

        # 2) MAD normalization + k grid on val syn
        val_mad = causal_mad_normalize(val_se, mad_w)
        test_mad = causal_mad_normalize(test_se, mad_w)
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
        best_k, best_f1 = k_grid[0], -1.0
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
                {"mad_window": mad_w, "mad_k": best_k, "mad_k_grid": k_grid},
            )
        )

        # 3) event metrics
        ev = event_precision_recall_f1(test_y, test_se, tau)
        m_ev = {**base_m, **ev}
        extended["event_prf1"].append(_aux_row("event_prf1", method_tag, m_ev, tau))

        # 4) top-1 / ucr_hit as working metric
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

        # 5) random adj baseline
        adj_rand = adj_best_f1_random_median(test_y, n_rand, seed)
        extended["adj_random"].append(
            {
                "variant": "adj_best_f1_random_median",
                "method": method_tag,
                "role": "auxiliary",
                "adj_best_f1_random_median": adj_rand,
                "n_seeds": n_rand,
                "adj_best_f1": base_m["adj_best_f1"],
            }
        )

        # 6) VUS
        v_roc = vus_roc(test_y, test_se)
        v_pr = vus_pr(test_y, test_se)
        extended["vus"].append(
            {
                "variant": "vus_range_auc",
                "method": method_tag,
                "role": "auxiliary",
                "vus_roc": v_roc,
                "vus_pr": v_pr,
                "vus_backend": vus_backend_name(),
                "adj_best_f1": base_m["adj_best_f1"],
            }
        )

        # 9) overlap stride 128 median recon
        test_ov = overlap_median_recon_scores(
            model, values, labels, test_sl, overlap_stride, device, batch_size
        )
        val_ov = overlap_median_recon_scores(
            model, values, labels, val_sl, overlap_stride, device, batch_size
        )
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

        working.append(
            _aux_row("primary_se_valmax_ref", method_tag, base_m, tau)
        )

    # 7) downsample x10 reference ZS only
    v_ds, lab_ds = downsample_block(values, labels, ds_factor)
    fit_stop = splits["fit"].stop // ds_factor
    val_stop = splits["val"].stop // ds_factor
    test_start = splits["test"].start // ds_factor
    splits_ds = {
        "fit": slice(0, fit_stop),
        "val": slice(fit_stop, val_stop),
        "test": slice(test_start, len(v_ds)),
    }
    zs_ds = WindowDataset(v_ds, lab_ds, splits_ds["test"], STRIDE_EVAL)
    recon_ds = reconstruct_part(model_zs, zs_ds, batch_size=batch_size, device=device)
    se_ds = score_from_recon(v_ds[splits_ds["test"]], recon_ds, "se")
    test_y_ds = lab_ds[splits_ds["test"]]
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
    se_up = upsample_repeat(se_ds, ds_factor, len(test_y))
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

    # 8) discord on 198
    train_raw = values[splits["fit"]]
    test_raw = values[test_sl]
    tr_ds, _ = downsample_block(train_raw, labels[splits["fit"]], discord_ds)
    te_ds, _ = downsample_block(test_raw, test_y, discord_ds)
    tr_len = len(tr_ds)
    period_d = estimate_period_acf(tr_ds, min_lag, min(max_lag, tr_len // 4))
    disc = discord_scores(tr_ds, te_ds, period_d)
    disc_full = np.zeros(len(test_y))
    disc_full[: len(disc)] = disc[: len(test_y)]
    tau_d = threshold_from_val(disc_full, "max")
    m_disc = evaluate_fn(test_y, disc_full, tau_d)
    extended["discord"].append(
        _aux_row(
            "discord_nn",
            "B_discord_reference",
            m_disc,
            tau_d,
            {"series_id": 198, "period": period_d, "downsample": discord_ds},
        )
    )

    for uid in panel_series_ids:
        pctx = prepare_series_context(uid, main_series=False)
        pv, plab, ps = pctx["values"], pctx["labels"], pctx["splits"]
        tr = pv[ps["fit"]]
        te = pv[ps["test"]]
        tr_d, _ = downsample_block(tr, plab[ps["fit"]], discord_ds)
        te_d, _ = downsample_block(te, plab[ps["test"]], discord_ds)
        per = estimate_period_acf(tr_d, min_lag, min(max_lag, len(tr_d) // 4))
        dsc = discord_scores(tr_d, te_d, per)
        te_y = plab[ps["test"]]
        sc = np.zeros(len(te_y))
        sc[: len(dsc)] = dsc[: len(te_y)]
        tau_p = threshold_from_val(sc, "max")
        m_p = evaluate_fn(te_y, sc, tau_p)
        extended["discord"].append(
            _aux_row(
                "discord_nn",
                f"panel_{uid}",
                m_p,
                tau_p,
                {"series_id": uid, "period": per, "downsample": discord_ds},
            )
        )

    wp = pd.DataFrame(working)
    ext_rows: List[dict] = []
    for key, rows in extended.items():
        for r in rows:
            r = dict(r)
            r["aux_group"] = key
            ext_rows.append(r)
    ext = pd.DataFrame(ext_rows)
    return wp, ext


def save_section7_auxiliary_csv(
    working: "pd.DataFrame",
    extended: "pd.DataFrame",
    results_dir,
) -> None:
    """Пишет working_point.csv и extended_auxiliary_*.csv по группам."""
    from pathlib import Path

    import pandas as pd

    results_dir = Path(results_dir)
    working.to_csv(results_dir / "working_point.csv", index=False)
    if extended.empty or "aux_group" not in extended.columns:
        if not extended.empty:
            extended.to_csv(results_dir / "extended_auxiliary.csv", index=False)
        return
    for group, sub in extended.groupby("aux_group"):
        sub.drop(columns=["aux_group"], errors="ignore").to_csv(
            results_dir / f"extended_{group}.csv",
            index=False,
        )