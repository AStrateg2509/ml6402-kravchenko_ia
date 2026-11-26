"""Загрузка данных для экспериментов ЛР1 (используется в отчёте, НЕ в lab1_<номер>.py).

Нужны pandas и scikit-learn (только для fetch_openml). Данные скачиваются с OpenML
один раз и кэшируются в ~/scikit_learn_data.

    from lab1_data import load_dataset, split, add_missing
    d = load_dataset("bike")
    X, y, w = d["X"], d["y"], d["sample_weight"]

Категориальные признаки закодированы целыми кодами (0, 1, 2, ...); их имена — в
d["cat_features"]. X — pandas.DataFrame с числовыми колонками; в свою модель
передавайте X.to_numpy(dtype=float).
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


def _mtpl(n_max, random_state):
    freq = fetch_openml(data_id=41214, as_frame=True).frame
    freq["IDpol"] = freq["IDpol"].astype(int)
    freq = freq.set_index("IDpol")
    sev = fetch_openml(data_id=41215, as_frame=True).frame
    sev["IDpol"] = sev["IDpol"].astype(int)
    sev = sev.groupby("IDpol")["ClaimAmount"].sum()
    df = freq.join(sev, how="left")
    df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0).astype(float)
    df["ClaimNb"] = df["ClaimNb"].astype(float).clip(upper=4)
    df["Exposure"] = df["Exposure"].astype(float).clip(upper=1.0)
    df["ClaimAmount"] = df["ClaimAmount"].clip(upper=200_000)
    # выплаты с нулевой суммой не считаем страховыми случаями
    df.loc[(df["ClaimAmount"] == 0) & (df["ClaimNb"] >= 1), "ClaimNb"] = 0
    cats = ["Area", "VehBrand", "VehGas", "Region"]
    nums = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
    df = _codes(df, cats)
    for c in nums:
        df[c] = df[c].astype(float)
    return df, cats, nums


def load_dataset(name, n_max=None, random_state=0):
    """Возвращает dict: X (DataFrame), y (ndarray), sample_weight (ndarray или None),
    cat_features (list[str]), task, description.

    n_max — ограничить число строк случайной подвыборкой (для больших наборов).
    """
    w = None
    if name == "bike":
        df = fetch_openml(data_id=42712, as_frame=True).frame
        y = df["count"].to_numpy(float)
        cats = ["season", "holiday", "workingday", "weather"]
        X = df.drop(columns=["count", "casual", "registered"])  # casual + registered = count
        X = _codes(X, cats)
        task, desc = "poisson", "Число прокатов велосипедов в час"
    elif name == "mtpl_premium":
        df, cats, nums = _mtpl(n_max, random_state)
        if n_max is None:
            n_max = 100_000  # полный набор — 678 тыс. строк
        y = (df["ClaimAmount"] / df["Exposure"]).to_numpy(float)
        w = df["Exposure"].to_numpy(float)
        X = df[cats + nums]
        task, desc = "tweedie", "Чистая премия: сумма выплат / экспозиция (вес = экспозиция)"
    elif name == "mtpl_severity":
        df, cats, nums = _mtpl(n_max, random_state)
        df = df[df["ClaimAmount"] > 0]
        y = (df["ClaimAmount"] / df["ClaimNb"].clip(lower=1)).to_numpy(float)
        w = df["ClaimNb"].clip(lower=1).to_numpy(float)
        X = df[cats + nums]
        task, desc = "gamma", "Средний размер выплаты (вес = число выплат)"
    elif name == "house":
        df = fetch_openml(data_id=42092, as_frame=True).frame
        y = df["price"].to_numpy(float) / 1000.0
        cats = ["zipcode"]
        X = df.drop(columns=["price", "id", "date"])
        X = _codes(X, cats)
        task, desc = "quantile", "Цена дома, тыс. $"
    elif name == "diamonds":
        df = fetch_openml(data_id=42225, as_frame=True).frame
        y = df["price"].to_numpy(float) / 1000.0
        cats = ["cut", "color", "clarity"]
        X = _codes(df.drop(columns=["price"]), cats)
        task, desc = "pseudohuber", "Цена бриллианта, тыс. $"
    elif name == "bank":
        df = fetch_openml(data_id=1461, as_frame=True).frame
        df = df.rename(columns={f"V{i + 1}": c for i, c in enumerate(BANK_COLUMNS)})
        y = (df["Class"].astype(str) == "2").to_numpy(float)
        cats = ["job", "marital", "education", "default", "housing", "loan", "contact",
                "month", "poutcome"]
        X = _codes(df.drop(columns=["Class"]), cats)
        task, desc = "focal", "Отклик на предложение депозита (1 = да)"
    else:
        raise ValueError(f"Неизвестный набор данных: {name}")

    X = X.astype(float).reset_index(drop=True)
    if n_max is not None and len(X) > n_max:
        idx = np.random.default_rng(random_state).choice(len(X), size=n_max, replace=False)
        idx.sort()
        X = X.iloc[idx].reset_index(drop=True)
        y = y[idx]
        w = None if w is None else w[idx]
    return {"X": X, "y": y, "sample_weight": w, "cat_features": cats, "task": task,
            "description": desc}


def split(X, y, sample_weight=None, valid_size=0.2, test_size=0.2, random_state=0):
    """Случайное разбиение на train / valid / test. Возвращает dict с ключами
    X_train, y_train, w_train, X_valid, ..., X_test, ... (X — numpy float)."""
    X = np.asarray(X, float)
    n = len(y)
    perm = np.random.default_rng(random_state).permutation(n)
    n_te = int(test_size * n)
    n_va = int(valid_size * n)
    parts = {"test": perm[:n_te], "valid": perm[n_te:n_te + n_va], "train": perm[n_te + n_va:]}
    out = {}
    for k, idx in parts.items():
        out[f"X_{k}"] = X[idx]
        out[f"y_{k}"] = np.asarray(y)[idx]
        out[f"w_{k}"] = None if sample_weight is None else np.asarray(sample_weight)[idx]
    return out


def add_missing(X, columns, rate, mechanism="MCAR", random_state=0):
    """Возвращает копию DataFrame с пропусками в columns.

    MCAR — каждый элемент пропадает с вероятностью rate.
    MNAR — вероятность пропуска растёт с рангом значения (большие значения
    пропадают чаще), в среднем доля пропусков ≈ rate.
    """
    X = X.copy()
    rng = np.random.default_rng(random_state)
    for c in columns:
        v = np.array(X[c], dtype=float)  # копия
        if mechanism == "MCAR":
            p = np.full(len(v), rate)
        elif mechanism == "MNAR":
            r = pd.Series(v).rank(pct=True).to_numpy()
            p = np.clip(2 * rate * r, 0, 1)
        else:
            raise ValueError(mechanism)
        v[rng.random(len(v)) < p] = np.nan
        X[c] = v
    return X
