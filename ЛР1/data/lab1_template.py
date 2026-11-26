STUDENT_ID = "0000000"  # номер зачётной книжки, как в списке группы

# Скопируйте сюда словарь из карточки вашего варианта (без изменений).
VARIANT = {
    "loss": "poisson",
    "loss_params": {},
    "twist": "monotone",
    "twist_params": {},
}

"""
ЛР1. Градиентный бустинг над гистограммными деревьями со своей функцией потерь.

Шаблон решения. Сохраните копию под именем lab1_<номер_зачётки>.py и реализуйте
всё, что помечено NotImplementedError.

Правила
-------
* Разрешены только numpy, scipy и стандартная библиотека Python.
* Имена классов, функций, аргументов и атрибутов НЕ менять: по ним работают тесты.
* Можно добавлять свои вспомогательные функции, классы и методы.
* При импорте файл ничего не обучает, не загружает и не печатает.
* Функции модификаций (в конце файла) реализуются только для ВАШЕЙ модификации;
  остальные можно оставить как есть.

Обозначения
-----------
F      — «сырой» прогноз модели (raw score), сумма init_score и вкладов деревьев;
ŷ      — итоговый прогноз, ŷ = transform(F) (например, exp(F) или sigmoid(F));
g, h   — градиент и гессиан функции потерь по F для каждого объекта;
G, H   — суммы g и h по объектам (в бине, листе, узле);
λ      — reg_lambda, γ — gamma (минимальный выигрыш для разбиения).

Значение в листе и выигрыш разбиения (ньютоновский шаг, как в XGBoost/LightGBM):
    w*   = -G / (H + λ)
    gain = 1/2 * [ G_L^2/(H_L+λ) + G_R^2/(H_R+λ) - G^2/(H+λ) ] - γ
"""

import numpy as np


# =============================================================================
# 1. Функции потерь
# =============================================================================

class Loss:
    """Базовый класс функции потерь. Все методы работают поэлементно.

    y, raw — одномерные массивы float одинаковой длины; возвращается массив той же длины.
    """

    def loss(self, y, raw):
        """Значение L(y, F) для каждого объекта — строго по формуле из карточки варианта."""
        raise NotImplementedError

    def grad(self, y, raw):
        """Первая производная dL/dF (выведите её сами и приведите вывод в отчёте)."""
        raise NotImplementedError

    def hess(self, y, raw):
        """ТОЧНАЯ вторая производная d²L/dF².

        Даже если она равна нулю или бывает отрицательной — возвращайте её как есть.
        Как с этим жить при построении деревьев, решается в GBDT, а не здесь.
        """
        raise NotImplementedError

    def init_score(self, y, sample_weight=None):
        """Оптимальная константа: argmin_c  sum_i w_i * L(y_i, c).

        Если явной формулы нет — найдите минимум численно (точность ~1e-8).
        sample_weight=None означает единичные веса.
        """
        raise NotImplementedError

    def transform(self, raw):
        """Перевод raw-прогноза в прогноз целевой переменной (identity, exp, sigmoid)."""
        return np.asarray(raw, dtype=float)


class SquaredLoss(Loss):
    """L = 1/2 (F - y)^2. Нужна всем: на ней проверяется построение деревьев."""


def make_loss(name, **params):
    """Фабрика функций потерь.

    Обязательно поддерживается name='squared' и функция потерь вашего варианта
    с параметрами из карточки, например make_loss('tweedie', power=1.35).
    Для неизвестного имени — ValueError.
    """
    raise NotImplementedError


# =============================================================================
# 2. Бинаризация признаков и гистограммы
# =============================================================================

class Binner:
    """Переводит вещественные признаки в номера бинов 0..n_bins_[j]-1.

    Правила для каждого признака j (по обучающей выборке, без учёта NaN):
    * если уникальных значений k <= max_bins — у каждого значения свой бин
      (n_bins_[j] = k), порядок значений сохраняется;
    * иначе — примерно равночастотные бины по квантилям, n_bins_[j] <= max_bins
      (совпадающие границы объединяются, поэтому бинов может быть чуть меньше);
    * новые значения (в т.ч. вне диапазона обучения) попадают в ближайший бин,
      больший x -> не меньший номер бина;
    * (только для модификации missing) NaN -> номер n_bins_[j].
    """

    def __init__(self, max_bins=255):
        self.max_bins = max_bins

    def fit(self, X):
        """Вычисляет границы бинов. Возвращает self. Должен установить self.n_bins_ (list[int])."""
        raise NotImplementedError

    def transform(self, X):
        """Возвращает целочисленный массив той же формы, что X."""
        raise NotImplementedError


def build_histogram(bins, grad, hess, n_bins):
    """Суммы градиентов и гессианов по бинам одного признака.

    bins — целые 0..n_bins-1, grad/hess — массивы той же длины.
    Возвращает (G, H) — два массива длины n_bins.
    """
    raise NotImplementedError


def leaf_value(G, H, reg_lambda):
    """w* = -G / (H + λ)."""
    raise NotImplementedError


def find_best_split(G_hist, H_hist, reg_lambda, gamma, min_child_weight,
                    monotone=0, lower=-np.inf, upper=np.inf):
    """Лучший порог по гистограмме одного признака.

    Разбиение с порогом t: бины 0..t идут влево, t+1..n_bins-1 — вправо,
    t = 0..n_bins-2. Допустимо, только если H_L >= min_child_weight и
    H_R >= min_child_weight. Выигрыш — формула gain из шапки файла.

    Возвращает (t, gain) для допустимого разбиения с максимальным gain при
    условии gain > 0; при равенстве gain выбирается меньший t. Если такого
    разбиения нет — (None, 0.0).

    monotone, lower, upper нужны только для модификации monotone (см. конец файла);
    при значениях по умолчанию они ни на что не влияют.
    """
    raise NotImplementedError


# =============================================================================
# 3. Бустинг
# =============================================================================

class GBDT:
    """Градиентный бустинг над гистограммными деревьями (ньютоновские шаги).

    Параметры
    ---------
    loss, loss_params   : имя функции потерь и её параметры для make_loss
    n_estimators        : максимальное число деревьев
    learning_rate       : шаг; вклад дерева = learning_rate * значение листа
    max_depth           : максимальная глубина (корень — глубина 0; max_depth=3 -> до 8 листьев);
                          None — без ограничения
    min_child_weight    : минимальная сумма гессианов (с учётом весов) в каждом потомке
    reg_lambda, gamma   : λ и γ из формул выше
    subsample           : доля объектов (без возвращения) для каждого дерева; 1.0 — все
    max_bins            : для Binner
    early_stopping_rounds : если задано и передан eval_set — остановиться, когда потеря на
                          валидации не улучшалась (строго) столько итераций подряд
    base_score          : если задано — использовать вместо init_score
    random_state        : seed для всей случайности (np.random.default_rng(random_state))

    Выбор разбиения в узле: лучший (признак, порог) по gain; при равенстве gain —
    признак с меньшим номером. Узел не делится, если достигнута max_depth или
    нет разбиения с gain > 0. Деревья строятся по уровням (depthwise).

    Параметры модификаций (нужны только для вашей):
    monotone_constraints           — monotone
    cat_features, cat_prior_weight — categorical
    grow_policy, max_leaves        — lossguide
    goss_top_rate, goss_other_rate — goss

    Атрибуты после fit
    ------------------
    init_score_   : float, начальный raw-прогноз
    trees_        : list деревьев (любой ваш формат); после ранней остановки — ровно
                    best_iteration_ деревьев
    evals_result_ : {'train': [...], 'valid': [...]} — после каждого дерева взвешенное
                    среднее Loss.loss на обучении и (если есть eval_set) невзвешенное
                    среднее на валидации
    best_iteration_ : число деревьев с минимальной потерей на валидации (первый минимум);
                    без eval_set — len(trees_)
    """

    def __init__(self, loss="squared", loss_params=None, n_estimators=100,
                 learning_rate=0.1, max_depth=6, min_child_weight=1.0,
                 reg_lambda=1.0, gamma=0.0, subsample=1.0, max_bins=255,
                 early_stopping_rounds=None, base_score=None, random_state=None,
                 monotone_constraints=None, cat_features=None, cat_prior_weight=1.0,
                 grow_policy="depthwise", max_leaves=None,
                 goss_top_rate=None, goss_other_rate=None):
        self.loss = loss
        self.loss_params = loss_params
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.subsample = subsample
        self.max_bins = max_bins
        self.early_stopping_rounds = early_stopping_rounds
        self.base_score = base_score
        self.random_state = random_state
        self.monotone_constraints = monotone_constraints
        self.cat_features = cat_features
        self.cat_prior_weight = cat_prior_weight
        self.grow_policy = grow_policy
        self.max_leaves = max_leaves
        self.goss_top_rate = goss_top_rate
        self.goss_other_rate = goss_other_rate

    def fit(self, X, y, sample_weight=None, eval_set=None):
        """X: (n, p) float, y: (n,), sample_weight: (n,) или None,
        eval_set: кортеж (X_val, y_val) или None. Возвращает self.

        Веса умножают градиенты и гессианы объектов и учитываются в init_score и
        evals_result_['train']. Объект с весом k должен давать тот же результат,
        что k копий объекта с весом 1 (при subsample=1).
        """
        raise NotImplementedError

    def predict_raw(self, X):
        """init_score_ + learning_rate * сумма значений листьев всех деревьев."""
        raise NotImplementedError

    def predict(self, X):
        """transform(predict_raw(X))."""
        raise NotImplementedError


# =============================================================================
# 4. Модификации. Реализуйте ТОЛЬКО свою (см. VARIANT["twist"]).
# =============================================================================

# ---- monotone: монотонные ограничения ---------------------------------------
# GBDT(monotone_constraints=[c_0, ..., c_{p-1}]), c_j ∈ {-1, 0, +1}:
# прогноз не убывает (+1) / не возрастает (-1) по признаку j при фиксированных остальных.
#
# У каждого узла есть границы [lower, upper] для значений листьев (у корня (-inf, +inf)).
# В find_best_split(..., monotone, lower, upper):
#     w_L = clip(-G_L/(H_L+λ), lower, upper),  w_R = clip(-G_R/(H_R+λ), lower, upper),
#     w_P = clip(-G/(H+λ), lower, upper)
#     obj(G, H, w) = G*w + 1/2*(H+λ)*w^2
#     gain = obj(G, H, w_P) - obj(G_L, H_L, w_L) - obj(G_R, H_R, w_R) - γ
#     при monotone=+1 разбиение допустимо только если w_L <= w_R, при -1 — если w_L >= w_R.
# (при бесконечных границах и monotone=0 это та же формула gain, что выше).
# После разбиения по признаку с c=+1: mid = (w_L + w_R)/2, левый потомок получает
# upper=min(upper, mid), правый — lower=max(lower, mid); для c=-1 наоборот.
# Разбиение по признаку с c=0 передаёт потомкам границы родителя. Лист = clip(w*, lower, upper).


# ---- missing: пропуски с выучиваемым направлением ----------------------------
def find_best_split_missing(G_hist, H_hist, G_nan, H_nan, reg_lambda, gamma, min_child_weight):
    """Как find_best_split, но объекты с NaN (суммы G_nan, H_nan) целиком уходят
    влево или вправо — выбирается лучший вариант.

    Кандидаты: для t = 0..n_bins-2 — «NaN влево» и «NaN вправо»; дополнительно
    t = n_bins-1 с «NaN вправо» (все значения слева, пропуски справа).
    При равенстве gain: меньший t, затем «NaN влево».
    Возвращает (t, gain, default_left) или (None, 0.0, True).
    На предсказании NaN идёт по default_left узла; если в обучении в узле не было
    NaN — влево.
    """
    raise NotImplementedError


# ---- categorical: ordered target statistics (как в CatBoost) -----------------
def ordered_target_statistics(cats, y, permutation, prior, prior_weight):
    """Кодирование категориального признака без утечки таргета.

    Объекты просматриваются в порядке permutation. Для объекта i с категорией c:
        ts_i = (S_c + a * prior) / (N_c + a),
    где S_c и N_c — сумма y и число объектов категории c, просмотренных ДО i,
    a = prior_weight. Возвращает массив ts в исходном порядке объектов.

    В GBDT(cat_features=[...], cat_prior_weight=a): prior = mean(y) обучающей выборки,
    permutation = rng.permutation(n) (rng из random_state); признак на обучении
    заменяется на ts. На предсказании: (S_c + a*prior)/(N_c + a) по всей обучающей
    выборке; новая категория -> prior.
    """
    raise NotImplementedError


# ---- lossguide: рост дерева по листьям --------------------------------------
# GBDT(grow_policy="lossguide", max_leaves=k, max_depth=None):
# на каждом шаге делится лист с наибольшим gain (при равенстве — созданный раньше),
# пока листьев меньше k и есть разбиение с gain > 0. max_depth (если не None) тоже
# ограничивает глубину.


# ---- goss: gradient-based one-side sampling (как в LightGBM) -----------------
def goss_sample(grad, top_rate, other_rate, rng):
    """grad — градиенты (уже умноженные на веса) всех n объектов.

    n_top = int(top_rate * n) объектов с наибольшим |grad| берутся все
    (сортировка по убыванию |grad|, при равенстве — по номеру объекта);
    из остальных случайно без возвращения берутся n_other = int(other_rate * n)
    объектов (rng.choice). Веса: 1 для top, (1 - top_rate) / other_rate для остальных.
    Возвращает (indices, weights). В GBDT(goss_top_rate=a, goss_other_rate=b) на
    каждой итерации дерево строится по этой выборке, g и h умножаются на weights.
    """
    raise NotImplementedError
