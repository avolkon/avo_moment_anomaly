"""Построение anomaly score и выбор порога по validation."""

from __future__ import annotations

import numpy as np

# Пороги только по val_scores — иначе утечка меток тестовой аномалии UCR.
# smooth>1 сглаживает шум recon без смены правила выбора τ на validation.


def score_from_recon(
    x: np.ndarray,
    x_hat: np.ndarray,
    kind: str = "se",
    smooth: int = 1,
) -> np.ndarray:
    """Считает пошаговый anomaly score из ряда и реконструкции.

    Параметры:
        x: наблюдаемый ряд.
        x_hat: реконструкция той же длины.
        kind: "se" (квадрат ошибки), "ae" (модуль), "window_mse" не здесь.
        smooth: если > 1 — центрированное скользящее среднее по score.
    Возвращает:
        Массив score той же длины, что x.
    """
    # SE/AE — пошаговая ошибка реконструкции без подбора порога по тесту.
    if kind == "se":
        s = (x - x_hat) ** 2
    elif kind == "ae":
        s = np.abs(x - x_hat)
    else:
        raise ValueError(f"Неизвестный kind score: {kind}")

    if smooth > 1:
        kernel = np.ones(smooth, dtype=np.float64) / smooth
        s = np.convolve(s, kernel, mode="same")
    return s.astype(np.float64)


def threshold_from_val(val_scores: np.ndarray, rule: str = "max") -> float:
    """Возвращает порог аномальности только по score validation-части.

    Параметры:
        val_scores: score точек validation (без аномалий по разметке UCR).
        rule: "max", "q999", "q99" или "mean3std".
    Возвращает:
        Порог tau; на тесте аномалия при score >= tau.
    """
    # Порог фиксируем по val, чтобы не подглядывать в тестовую аномалию.
    rules = {
        "max": lambda s: float(np.max(s)),
        "q999": lambda s: float(np.quantile(s, 0.999)),
        "q99": lambda s: float(np.quantile(s, 0.99)),
        "mean3std": lambda s: float(np.mean(s) + 3 * np.std(s)),
    }
    if rule not in rules:
        raise ValueError(f"Неизвестное правило порога: {rule}")
    return rules[rule](val_scores)


def window_mse_score(
    x: np.ndarray,
    x_hat: np.ndarray,
    win: int = 512,
) -> np.ndarray:
    """MSE по скользящему окну, разнесённое на каждую точку.

    Параметры:
        x: наблюдаемый ряд.
        x_hat: реконструкция.
        win: длина окна усреднения SE.
    Возвращает:
        Score на каждой точке.
    """
    # Оконный MSE размазывает локальный всплеск ошибки на соседние точки.
    se = (x - x_hat) ** 2
    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(se, kernel, mode="same").astype(np.float64)
