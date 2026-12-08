STUDENT_ID = "2024-00034"  # номер зачётной книжки, как в списке группы

# Скопируйте сюда словарь из карточки вашего варианта (без изменений).
VARIANT = {
    "calibrator": "platt",
    "calibrator_params": {},
    "conformal": "aci",
    "conformal_params": {"alpha": 0.2, "gamma": 0.01, "window": 200},
}

"""
ЛР2. Надёжность предсказаний: калибровка вероятностей и конформные предсказания.

Шаблон решения. Сохраните копию под именем lab2_<номер_зачётки>.py и реализуйте
всё, что помечено NotImplementedError.

Правила
-------
* Разрешены только numpy, scipy и стандартная библиотека Python.
* Имена классов, функций, аргументов и атрибутов НЕ менять: по ним работают тесты.
* Можно добавлять свои вспомогательные функции и классы.
* При импорте файл ничего не обучает, не загружает и не печатает.
* Разделы 1 и 2 — для всех. Из раздела 3 реализуется только ВАШ калибратор
  (VARIANT["calibrator"]), из раздела 4 — только ВАШ конформный метод
  (VARIANT["conformal"]); остальное можно оставить как есть.

Порядковая статистика для конформных методов
--------------------------------------------
Во всех формулах k-я порядковая статистика (k-е наименьшее значение, k с единицы)
с номером k = ⌈(n + 1)(1 − α)⌉ вычисляется строго так:

    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))

(поправка 1e-9 убирает ошибки округления, когда (n + 1)(1 − α) — целое число).
"""

import numpy as np
from scipy.special import expit


# =============================================================================
# 1. Метрики калибровки (для всех)
# =============================================================================

def reliability_curve(y, p, n_bins=10, strategy="uniform"):
    """Кривая надёжности для бинарной классификации.

    y — метки 0/1, p — предсказанные вероятности класса 1 (в [0, 1]).

    Разбиение на бины:
    * strategy="uniform":  бин объекта = min(floor(p * n_bins), n_bins - 1);
    * strategy="quantile": объекты сортируются по p (np.argsort(p, kind="stable")),
      и отсортированный массив индексов делится на n_bins частей функцией
      np.array_split — i-я часть образует бин i.

    Возвращает три массива только по НЕПУСТЫМ бинам, в порядке номеров бинов:
    (среднее p в бине, доля y = 1 в бине, число объектов в бине).
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if strategy == "uniform":
        bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    elif strategy == "quantile":
        groups = np.array_split(np.argsort(p, kind="stable"), n_bins)
        bins = np.empty(len(p), dtype=int)
        for index, group in enumerate(groups):
            bins[group] = index
    else:
        raise ValueError("Unknown binning strategy")
    counts = np.bincount(bins, minlength=n_bins)
    keep = counts > 0
    mean_p = np.bincount(bins, weights=p, minlength=n_bins)[keep] / counts[keep]
    freq = np.bincount(bins, weights=y, minlength=n_bins)[keep] / counts[keep]
    return mean_p, freq, counts[keep]


def ece(y, p, n_bins=10, strategy="uniform"):
    """Expected calibration error: sum_b (n_b / n) * |доля y=1 в b - среднее p в b|."""
    mean_p, freq, counts = reliability_curve(y, p, n_bins, strategy)
    return float(np.average(np.abs(freq - mean_p), weights=counts))


# =============================================================================
# 2. Ядро конформных предсказаний (для всех)
# =============================================================================

def conformal_quantile(scores, alpha):
    """k-е наименьшее значение scores, k = ⌈(n + 1)(1 − α)⌉ (формула из шапки файла).

    Если k > n — вернуть +inf; если k < 1 — вернуть -inf. Вернуть float.
    """
    scores = np.asarray(scores, dtype=float)
    k = int(np.ceil((len(scores) + 1) * (1 - alpha) - 1e-9))
    if k > len(scores):
        return np.inf
    if k < 1:
        return -np.inf
    return float(np.partition(scores, k - 1)[k - 1])


def split_conformal_interval(y_cal, pred_cal, pred_test, alpha):
    """Split conformal для регрессии с оценкой несоответствия |y - ŷ|.

    q = conformal_quantile(|y_cal - pred_cal|, alpha); интервал [ŷ - q, ŷ + q].
    Возвращает (lo, hi) — два массива длины len(pred_test).
    """
    q = conformal_quantile(np.abs(np.asarray(y_cal) - np.asarray(pred_cal)), alpha)
    pred = np.asarray(pred_test)
    return pred - q, pred + q


def cqr_interval(y_cal, lo_cal, hi_cal, lo_test, hi_test, alpha):
    """Conformalized quantile regression (Romano et al., 2019).

    lo_*, hi_* — прогнозы нижнего и верхнего квантилей.
    Оценка: s = max(lo_cal - y_cal, y_cal - hi_cal); q = conformal_quantile(s, alpha);
    интервал [lo_test - q, hi_test + q]. Возвращает (lo, hi).
    """
    y = np.asarray(y_cal)
    q = conformal_quantile(np.maximum(np.asarray(lo_cal) - y, y - np.asarray(hi_cal)), alpha)
    return np.asarray(lo_test) - q, np.asarray(hi_test) + q


def lac_sets(probs_cal, y_cal, probs_test, alpha):
    """Множества классов с оценкой s = 1 - p_y (LAC, «least ambiguous classifier»).

    probs_* — матрицы вероятностей (n × K), y_cal — метки 0..K-1.
    q = conformal_quantile(1 - probs_cal[i, y_i], alpha).
    Возвращает булеву матрицу (m × K): True, если 1 - p_k <= q.
    """
    scores = 1 - np.asarray(probs_cal)[np.arange(len(y_cal)), np.asarray(y_cal, dtype=int)]
    return 1 - np.asarray(probs_test) <= conformal_quantile(scores, alpha)


# =============================================================================
# 3. Калибраторы. Реализуйте ТОЛЬКО свой (VARIANT["calibrator"]).
# =============================================================================
# Общий интерфейс: fit(s, y, sample_weight=None) -> self; predict_proba(s) -> вероятности
# класса 1 (одномерный массив). s — оценки базовой модели, y — метки 0/1,
# sample_weight=None означает единичные веса.

class PlattScaling:
    """calibrator = "platt". P(y=1|s) = σ(a·s + b), σ(z) = 1/(1 + e^{-z}).

    a, b минимизируют взвешенную логистическую потерю со сглаженными целями Платта:
        t_i = (N+ + 1)/(N+ + 2) для y_i = 1,   t_i = 1/(N- + 2) для y_i = 0,
    где N+ и N- — суммы весов положительных и отрицательных объектов:
        sum_i w_i * [ -t_i log σ(a s_i + b) - (1 - t_i) log(1 - σ(a s_i + b)) ].
    Оптимизация — методом Ньютона (задача выпуклая), точность по параметрам ~1e-10.
    Атрибуты после fit: a_, b_.
    """

    def fit(self, s, y, sample_weight=None):
        s = np.asarray(s, dtype=float)
        y = np.asarray(y)
        w = np.ones_like(s) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("Weights must be nonnegative and have positive sum")
        pos, neg = w[y == 1].sum(), w[y == 0].sum()
        target = np.where(y == 1, (pos + 1) / (pos + 2), 1 / (neg + 2))
        prior = np.average(target, weights=w)
        intercept = np.log(prior / (1 - prior))
        center = np.average(s, weights=w)
        scale = np.sqrt(np.average((s - center) ** 2, weights=w))
        if np.ptp(s[w > 0]) == 0 or pos == 0 or neg == 0:
            self.a_, self.b_ = 0.0, intercept
            return self

        design = np.column_stack(((s - center) / scale, np.ones_like(s)))
        coef = np.array([0.0, intercept])
        for _ in range(100):
            z = design @ coef
            p = expit(z)
            grad = design.T @ (w * (p - target))
            curvature = w * p * expit(-z)
            hessian = design.T @ (curvature[:, None] * design)
            step = np.linalg.solve(hessian, grad)
            if np.max(np.abs(step)) < 1e-11:
                break
            # Backtrack large steps. Close to the minimum loss differences round to zero.
            factor = 1.0
            if np.max(np.abs(step)) > 1e-5:
                loss = np.dot(w, np.logaddexp(0, z) - target * z)
                while factor > 1e-12:
                    trial = design @ (coef - factor * step)
                    if np.dot(w, np.logaddexp(0, trial) - target * trial) <= loss:
                        break
                    factor *= 0.5
            coef -= factor * step
        self.a_ = coef[0] / scale
        self.b_ = coef[1] - center * self.a_
        return self

    def predict_proba(self, s):
        return expit(self.a_ * np.asarray(s, dtype=float) + self.b_)


class IsotonicCalibration:
    """calibrator = "isotonic". Неубывающая кусочно-постоянная функция (алгоритм PAV).

    fit: объекты с одинаковой оценкой s сначала объединяются в одну точку (взвешенное
    среднее y, сумма весов); затем по возрастанию s выполняется PAV (pool adjacent
    violators) с весами. Атрибуты: x_ — уникальные значения s по возрастанию,
    y_ — подобранные значения в этих точках.
    predict_proba: линейная интерполяция между точками (x_, y_), за пределами
    диапазона — крайние значения (как np.interp).
    """

    def fit(self, s, y, sample_weight=None):
        raise NotImplementedError

    def predict_proba(self, s):
        raise NotImplementedError


class HistogramBinning:
    """calibrator = "histogram". Равночастотные бины со сглаживанием к априорной вероятности.

    fit: объекты сортируются по s (np.argsort(s, kind="stable")) и делятся на n_bins
    групп функцией np.array_split (пустые группы отбрасываются). Для группы b:
        p_b = (sum w·y + a·prior) / (sum w + a),   a = prior_weight,
        prior = sum w·y / sum w по всей выборке.
    Атрибуты: p_ — массив p_b; edges_ — максимумы s в каждой группе, кроме последней.
    predict_proba(s): номер бина = np.searchsorted(edges_, s, side="left"), ответ p_[бин].
    """

    def __init__(self, n_bins=10, prior_weight=1.0):
        self.n_bins = n_bins
        self.prior_weight = prior_weight

    def fit(self, s, y, sample_weight=None):
        raise NotImplementedError

    def predict_proba(self, s):
        raise NotImplementedError


class BetaCalibration:
    """calibrator = "beta" (Kull, Silva Filho, Flach, 2017). Вход — вероятности p.

    p обрезается до [1e-6, 1 - 1e-6]. Модель:
        P(y=1|p) = σ(a·ln p − b·ln(1 − p) + c)
    — логистическая регрессия на признаках [ln p, −ln(1 − p)] со свободным членом,
    без регуляризации, взвешенная, метод Ньютона. Ограничения a, b >= 0:
    * если после обучения a < 0 — переобучить без признака ln p (a = 0);
      если после этого b < 0 — b = 0 и обучить только свободный член;
    * иначе если b < 0 — переобучить без признака −ln(1 − p) (b = 0);
      если после этого a < 0 — a = 0 и обучить только свободный член.
    Атрибуты: a_, b_, c_.
    """

    def fit(self, p, y, sample_weight=None):
        raise NotImplementedError

    def predict_proba(self, p):
        raise NotImplementedError


class VennAbers:
    """calibrator = "venn_abers" — индуктивный предиктор Венна–Абера (Vovk et al., 2015).

    fit запоминает калибровочную выборку (s, y, веса).
    predict_interval(s) для каждой тестовой оценки t возвращает пару (p0, p1):
        p0 = значение изотонической регрессии (как в IsotonicCalibration, с объединением
             совпадающих s), обученной на калибровочной выборке + точка (t, y=0, вес 1),
             в точке t;
        p1 — то же с точкой (t, y=1, вес 1).
    predict_proba(s) = p1 / (1 − p0 + p1).
    Возвращает (p0, p1) — два массива.
    """

    def fit(self, s, y, sample_weight=None):
        raise NotImplementedError

    def predict_interval(self, s):
        raise NotImplementedError

    def predict_proba(self, s):
        raise NotImplementedError


def make_calibrator(name, **params):
    """Фабрика: make_calibrator("histogram", n_bins=12, prior_weight=2.0) и т. п.

    Обязательно поддерживается калибратор вашего варианта; неизвестное имя — ValueError.
    """
    if name == "platt":
        return PlattScaling(**params)
    raise ValueError(f"Unsupported calibrator: {name}")


# =============================================================================
# 4. Конформные методы. Реализуйте ТОЛЬКО свой (VARIANT["conformal"]).
# =============================================================================

def normalized_interval(y_cal, pred_cal, sigma_cal, pred_test, sigma_test, alpha):
    """conformal = "normalized" — локально-адаптивный split conformal.

    sigma_* > 0 — оценка масштаба ошибки для каждого объекта (например, прогноз |y - ŷ|
    второй моделью). s = |y_cal - pred_cal| / sigma_cal, q = conformal_quantile(s, alpha),
    интервал [ŷ - q·σ, ŷ + q·σ]. Возвращает (lo, hi).
    """
    raise NotImplementedError


def cv_plus_interval(residuals, fold_ids, test_pred_by_fold, alpha):
    """conformal = "cv_plus" — CV+ (Barber et al., 2021).

    residuals[i] = |y_i − μ̂_{−k(i)}(x_i)| — остатки на отложенном фолде (n,);
    fold_ids[i] = k(i) ∈ {0..K−1} — фолд объекта i;
    test_pred_by_fold[k, j] = μ̂_{−k}(x_j) — прогноз модели, обученной без фолда k,
    на тестовом объекте j (форма K × m).

    Для каждого тестового j:
        hi_j = k_hi-е наименьшее из { μ̂_{−k(i)}(x_j) + R_i },  k_hi = ⌈(n+1)(1−α)⌉ (как в шапке);
        lo_j = k_lo-е наименьшее из { μ̂_{−k(i)}(x_j) − R_i },  k_lo = int(np.floor((n+1)*alpha + 1e-9)).
    Если k_hi > n — hi_j = +inf; если k_lo < 1 — lo_j = −inf. Возвращает (lo, hi).
    """
    raise NotImplementedError


def aps_sets(probs_cal, y_cal, probs_test, alpha):
    """conformal = "aps" — adaptive prediction sets (Romano et al., 2020), без рандомизации.

    Для объекта с вероятностями π классы упорядочиваются по убыванию π
    (np.argsort(-π, kind="stable"): при равенстве — меньший номер класса раньше).
    Оценка класса y: s(x, y) = накопленная сумма π в этом порядке до y включительно
    (np.cumsum по отсортированным вероятностям).
    q = conformal_quantile(s(x_i, y_i) по калибровке, alpha).
    Множество: {y : s(x, y) <= q} (может быть пустым). Возвращает булеву матрицу (m × K).
    """
    raise NotImplementedError


def mondrian_sets(probs_cal, y_cal, probs_test, alpha):
    """conformal = "mondrian" — условное по классам (Mondrian) конформное предсказание.

    Для каждого класса k: q_k = conformal_quantile(1 − probs_cal[i, k] по объектам
    калибровки с y_i = k, alpha) (если таких объектов нет — +inf).
    Множество: {k : 1 − π_k <= q_k}. Число классов K = probs_test.shape[1].
    Возвращает булеву матрицу (m × K).
    """
    raise NotImplementedError


def weighted_conformal_interval(y_cal, pred_cal, w_cal, pred_test, w_test, alpha):
    """conformal = "weighted" — конформное предсказание при сдвиге ковариат
    (Tibshirani et al., 2019).

    w_cal, w_test — веса (отношение плотностей теста и калибровки) w(x) > 0.
    Оценки s_i = |y_i − ŷ_i|. Для тестового объекта j:
        p_i = w_cal[i] / (W + w_test[j]),  W = sum w_cal;  масса w_test[j]/(W + w_test[j]) — в +inf.
        q_j = min{ s_i : sum_{l: s_l <= s_i} p_l >= 1 − α }  (при сравнении суммируйте
        веса по возрастанию s; если такого s_i нет — q_j = +inf).
    Интервал [ŷ_j − q_j, ŷ_j + q_j]. Возвращает (lo, hi).
    """
    raise NotImplementedError


def aci_intervals(y, pred, alpha, gamma, window):
    """conformal = "aci" — adaptive conformal inference (Gibbs, Candès, 2021), онлайн.

    Объекты приходят по порядку t = 0..T−1. s_t = |y_t − pred_t|. α_0 = alpha.
    На шаге t:
        past = s[max(0, t − window) : t]                  (последние window оценок)
        q_t  = conformal_quantile(past, α_t), если past непусто, иначе +inf
               (α_t может выйти за (0, 1): тогда k > n -> +inf, k < 1 -> −inf)
        lo_t, hi_t = pred_t − q_t, pred_t + q_t
        err_t = 1, если y_t < lo_t или y_t > hi_t, иначе 0
        α_{t+1} = α_t + gamma · (alpha − err_t)
    Возвращает (lo, hi, alphas), где alphas[t] = α_t — значение, использованное на шаге t.
    """
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    residuals = np.empty(len(y))
    lo, hi, levels = (np.empty(len(y)) for _ in range(3))
    level = alpha
    for t, forecast in enumerate(pred):
        levels[t] = level
        history = residuals[max(0, t - window):t]
        q = conformal_quantile(history, level) if len(history) else np.inf
        lo[t], hi[t] = forecast - q, forecast + q
        miss = y[t] < lo[t] or y[t] > hi[t]
        level += gamma * (alpha - int(miss))
        residuals[t] = abs(y[t] - forecast)
    return lo, hi, levels
