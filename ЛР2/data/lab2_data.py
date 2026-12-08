"""Загрузка данных для экспериментов ЛР2 (используется в отчёте, НЕ в lab2_<номер>.py).

Нужны pandas и scikit-learn (только для fetch_openml). Данные скачиваются с OpenML
один раз и кэшируются в ~/scikit_learn_data.

    from lab2_data import load_dataset, split3, covariate_shift_split
    d = load_dataset("bank")
    X, y = d["X"], d["y"]

Категориальные признаки закодированы целыми кодами; X — pandas.DataFrame с числовыми
колонками, в свою модель передавайте X.to_numpy(dtype=float).

Наборы:
    бинарные (для калибровки): "bank", "credit_default", "adult"
    регрессия: "house", "house_shift" (то же, что house), "diamonds", "bike" (по времени!)
    многоклассовые: "letter" (26 классов), "covertype" (7 классов)
"""
import ssl

ssl._create_default_https_context = ssl._create_stdlib_context

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

BANK_COLUMNS = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
                "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome"]


def _codes(df, cols):
    for c in cols:
        df[c] = df[c].astype(str).str.strip("'").astype("category").cat.codes.astype(float)
    return df


def _frame(data_id):
    # Bike contains boolean categories that the pandas ARFF parser treats as strings.
    if data_id == 42712:
        return fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff").frame
    return fetch_openml(data_id=data_id, as_frame=True).frame


def load_dataset(name, n_max=None, random_state=0):
    """Возвращает dict: X (DataFrame), y (ndarray), task ("binary" | "regression" |
    "multiclass"), cat_features, description; для многоклассовых — ещё classes.

    n_max — ограничить число строк случайной подвыборкой (для "bike" подвыборка
    сохраняет порядок по времени).
    """
    classes = None
    if name == "bank":
        df = _frame(1461).rename(columns={f"V{i + 1}": c for i, c in enumerate(BANK_COLUMNS)})
        y = (df["Class"].astype(str) == "2").to_numpy(float)
        cats = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
        X = _codes(df.drop(columns=["Class"]), cats)
        task, desc = "binary", "Отклик на предложение депозита (1 = да)"
    elif name == "credit_default":
        df = _frame(42477)
        y = df["y"].astype(str).astype(int).to_numpy(float)
        X = df.drop(columns=["y", "id"], errors="ignore")
        cats = []
        task, desc = "binary", "Дефолт по кредитной карте в следующем месяце (1 = да)"
    elif name == "adult":
        df = _frame(1590)
        y = (df["class"].astype(str).str.strip() == ">50K").to_numpy(float)
        cats = ["workclass", "education", "marital-status", "occupation", "relationship", "race",
                "sex", "native-country"]
        X = _codes(df.drop(columns=["class"]), cats)
        task, desc = "binary", "Доход больше 50K $ в год (1 = да)"
    elif name in ("house", "house_shift"):
        df = _frame(42092)
        y = df["price"].to_numpy(float) / 1000.0
        cats = ["zipcode"]
        X = _codes(df.drop(columns=["price", "id", "date"]), cats)
        task, desc = "regression", "Цена дома, тыс. $"
    elif name == "diamonds":
        df = _frame(42225)
        y = df["price"].to_numpy(float) / 1000.0
        cats = ["cut", "color", "clarity"]
        X = _codes(df.drop(columns=["price"]), cats)
        task, desc = "regression", "Цена бриллианта, тыс. $"
    elif name == "bike":
        df = _frame(42712)
        y = df["count"].to_numpy(float)
        cats = ["season", "holiday", "workingday", "weather"]
        X = _codes(df.drop(columns=["count", "casual", "registered"], errors="ignore"), cats)
        task, desc = "regression", "Число прокатов в час; строки упорядочены по времени — не перемешивайте"
    elif name == "letter":
        df = _frame(6)
        lab = df["class"].astype(str)
        classes = sorted(lab.unique())
        y = lab.map({c: i for i, c in enumerate(classes)}).to_numpy(int)
        X = df.drop(columns=["class"])
        cats = []
        task, desc = "multiclass", "Распознавание букв по 16 признакам изображения, 26 классов"
    elif name == "covertype":
        df = _frame(1596)
        lab = df["class"].astype(str)
        classes = sorted(lab.unique(), key=lambda v: int(v) if v.isdigit() else v)
        y = lab.map({c: i for i, c in enumerate(classes)}).to_numpy(int)
        X = df.drop(columns=["class"])
        for c in X.columns:
            if not pd.api.types.is_numeric_dtype(X[c]):
                X[c] = X[c].astype(str).astype(float)
        cats = []
        if n_max is None:
            n_max = 50_000  # полный набор — 581 тыс. строк
        task, desc = "multiclass", "Тип лесного покрова, 7 классов (сильный дисбаланс)"
    else:
        raise ValueError(f"Неизвестный набор данных: {name}")

    X = X.astype(float).reset_index(drop=True)
    if n_max is not None and len(X) > n_max:
        idx = np.sort(np.random.default_rng(random_state).choice(len(X), size=n_max, replace=False))
        X, y = X.iloc[idx].reset_index(drop=True), y[idx]
    out = {"X": X, "y": y, "task": task, "cat_features": cats, "description": desc}
    if classes is not None:
        out["classes"] = classes
    return out


def split3(X, y, sizes=(0.5, 0.25, 0.25), random_state=0, shuffle=True):
    """Разбиение на train / cal / test в долях sizes. shuffle=False — по порядку строк
    (для данных, упорядоченных по времени). Возвращает dict с X_train, y_train, X_cal, ..."""
    X = np.asarray(X, float)
    y = np.asarray(y)
    n = len(y)
    idx = np.random.default_rng(random_state).permutation(n) if shuffle else np.arange(n)
    a = int(sizes[0] * n)
    b = a + int(sizes[1] * n)
    parts = {"train": idx[:a], "cal": idx[a:b], "test": idx[b:]}
    out = {}
    for k, ii in parts.items():
        out[f"X_{k}"], out[f"y_{k}"] = X[ii], y[ii]
    return out


def covariate_shift_split(X_df, y, feature, strength=1.0, random_state=0):
    """Сдвиг ковариат между калибровкой и тестом по признаку feature.

    Половина данных -> источник (train 50% / cal 50%), другая половина -> кандидаты в тест.
    Кандидат попадает в тест с вероятностью ∝ exp(strength · z), где z — стандартизованный
    feature. Тогда плотность теста / плотность источника ∝ exp(strength · z) — это
    «истинные» веса w(x) (возвращаются для сравнения с вашей оценкой).
    """
    rng = np.random.default_rng(random_state)
    X = X_df.to_numpy(float)
    y = np.asarray(y, float)
    z = (X_df[feature].to_numpy(float) - X_df[feature].mean()) / X_df[feature].std()
    idx = rng.permutation(len(y))
    src, cand = idx[: len(y) // 2], idx[len(y) // 2:]
    acc = np.exp(strength * z[cand])
    test = cand[rng.random(len(cand)) < acc / acc.max()]
    tr, cal = src[: len(src) // 2], src[len(src) // 2:]
    w = np.exp(strength * z)
    return {"X_train": X[tr], "y_train": y[tr], "X_cal": X[cal], "y_cal": y[cal],
            "X_test": X[test], "y_test": y[test], "w_cal_true": w[cal], "w_test_true": w[test]}
