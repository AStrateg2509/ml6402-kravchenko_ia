#!/usr/bin/env python3
"""Публичные тесты ЛР1 для самопроверки.

    python lab1_public_tests.py lab1_<номер_зачётки>.py

Проверяют формат файла, согласованность ваших формул (численные производные),
простые примеры и работоспособность модели. Прохождение публичных тестов
НЕ гарантирует прохождение скрытых: там другие данные и сравнение с эталоном.
Вариант берётся из словаря VARIANT в вашем файле.
"""
import ast
import contextlib
import importlib.util
import io
import sys
import time
import traceback

import numpy as np

ALLOWED = {"numpy", "scipy", "math", "cmath", "typing", "dataclasses", "collections", "heapq",
           "itertools", "functools", "abc", "warnings", "time", "copy", "__future__", "enum",
           "bisect", "random", "numbers", "operator", "statistics"}
LOSSES = {"poisson": [], "tweedie": ["power"], "gamma": [], "quantile": ["alpha"],
          "pseudohuber": ["delta"], "focal": ["gamma"]}
TWISTS = ["monotone", "missing", "categorical", "lossguide", "goss"]

results = []


def check(name):
    def deco(fn):
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                msg = fn()
            results.append((True, name, msg or ""))
        except NotImplementedError:
            results.append((False, name, "не реализовано (NotImplementedError)"))
        except AssertionError as e:
            results.append((False, name, str(e)))
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc(limit=2).strip().splitlines()[-3:]
            results.append((False, name, f"{type(e).__name__}: {e} | " + " / ".join(tb)))
        dt = time.perf_counter() - t0
        if dt > 30:
            results[-1] = (results[-1][0], results[-1][1], results[-1][2] + f" (долго: {dt:.0f} с)")
        return fn
    return deco


def close(a, b, rtol=1e-6, atol=1e-9, what=""):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: форма {a.shape}, ожидалась {b.shape}"
    assert np.all(np.isfinite(a)), f"{what}: есть nan/inf"
    bad = np.abs(a - b) > atol + rtol * np.abs(b)
    if bad.any():
        k = int(np.argmax(bad))
        raise AssertionError(f"{what}: {a.flat[k]!r} вместо {b.flat[k]!r}")


# ---------------------------------------------------------------------------
# Формулы потерь (как в карточках вариантов)
# ---------------------------------------------------------------------------

def formula(name, p, y, F):
    if name == "squared":
        return 0.5 * (F - y) ** 2
    if name == "poisson":
        return np.exp(F) - y * F
    if name == "tweedie":
        q = p["power"]
        return -y * np.exp((1 - q) * F) / (1 - q) + np.exp((2 - q) * F) / (2 - q)
    if name == "gamma":
        return y * np.exp(-F) + F
    if name == "quantile":
        a = p["alpha"]
        return np.maximum(a * (y - F), (a - 1) * (y - F))
    if name == "pseudohuber":
        d = p["delta"]
        return d * d * (np.sqrt(1 + ((F - y) / d) ** 2) - 1)
    if name == "focal":
        g = p["gamma"]
        pr = 1 / (1 + np.exp(-F))
        return -(y * (1 - pr) ** g * np.log(pr) + (1 - y) * pr ** g * np.log(1 - pr))
    raise ValueError(name)


def transform_ref(name, F):
    if name in ("poisson", "tweedie", "gamma"):
        return np.exp(F)
    if name == "focal":
        return 1 / (1 + np.exp(-F))
    return F


def ydata(name, rng, n):
    if name in ("squared", "quantile", "pseudohuber"):
        return rng.normal(0, 2, n)
    if name == "poisson":
        return rng.poisson(2.0, n).astype(float)
    if name == "tweedie":
        return np.where(rng.random(n) < 0.4, 0.0, rng.gamma(2.0, 1.5, n))
    if name == "gamma":
        return rng.gamma(2.0, 1.5, n)
    return (rng.random(n) < 0.3).astype(float)


def golden_min(f, lo, hi, iters=200):
    phi = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    for _ in range(iters):
        if f(c) < f(d):
            b = d
        else:
            a = c
        c, d = b - phi * (b - a), a + phi * (b - a)
    return (a + b) / 2


def synth(rng, n, p=5):
    X = rng.uniform(-2, 2, size=(n, p))
    f = np.sin(1.5 * X[:, 0]) + 0.5 * X[:, 1] * (X[:, 2] > 0) - 0.3 * X[:, 3]
    return X, f


def y_for(name, p, f, rng):
    if name == "squared" or name in ("quantile", "pseudohuber"):
        return 2 * f + rng.normal(0, 0.5, len(f))
    if name == "poisson":
        return rng.poisson(np.exp(0.3 + 0.7 * f)).astype(float)
    if name == "tweedie":
        mu = np.exp(0.3 + 0.7 * f)
        return np.where(rng.random(len(f)) < 0.4, 0.0, rng.gamma(2.0, mu / 1.2))
    if name == "gamma":
        return rng.gamma(3.0, np.exp(1 + 0.7 * f) / 3.0)
    return (rng.random(len(f)) < 1 / (1 + np.exp(-(2 * f - 1.5)))).astype(float)


# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    path = sys.argv[1]
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)

    sid, V = None, None
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "STUDENT_ID":
                sid = ast.literal_eval(node.value)
            if node.targets[0].id == "VARIANT":
                V = ast.literal_eval(node.value)

    @check("Формат файла: STUDENT_ID, VARIANT, разрешённые импорты")
    def _():
        assert sid and sid != "0000000", "впишите свой номер зачётки в STUDENT_ID"
        assert isinstance(V, dict) and V.get("loss") in LOSSES and V.get("twist") in TWISTS, \
            "VARIANT должен совпадать со словарём из карточки варианта"
        for k in LOSSES[V["loss"]]:
            assert k in V.get("loss_params", {}), f"в loss_params нет параметра {k}"
        bad = []
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            bad += [n for n in names if n.split(".")[0] not in ALLOWED]
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and \
                    node.func.id in {"exec", "eval", "compile", "__import__", "open"}:
                bad.append(node.func.id + "()")
        assert not bad, f"запрещено: {bad}"
        if f"lab1_{sid}" not in path:
            return f"совет: назовите файл lab1_{sid}.py"

    if not results[-1][0]:
        report()
        return

    t0 = time.perf_counter()
    spec = importlib.util.spec_from_file_location("student_solution", path)
    S = importlib.util.module_from_spec(spec)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        spec.loader.exec_module(S)
    t_imp = time.perf_counter() - t0

    @check("Импорт файла быстрый и без вывода")
    def _():
        assert t_imp < 5, f"импорт занял {t_imp:.1f} с — уберите вычисления с верхнего уровня"
        assert out.getvalue() == "", "при импорте файл что-то печатает"

    rng = np.random.default_rng(12345)
    L_name, L_par = V["loss"], V["loss_params"]

    for name, par in [("squared", {}), (L_name, L_par)]:
        n = 300
        y = ydata(name, rng, n)
        F = rng.uniform(-2.5, 2.5, n) + 1e-3
        w = rng.integers(1, 4, n).astype(float)

        @check(f"{name}: loss() совпадает с формулой из карточки")
        def _():
            close(S.make_loss(name, **par).loss(y, F), formula(name, par, y, F), what="loss")

        @check(f"{name}: grad() = численная производная вашей loss()")
        def _():
            Lo = S.make_loss(name, **par)
            e = 1e-6
            num = (Lo.loss(y, F + e) - Lo.loss(y, F - e)) / (2 * e)
            close(Lo.grad(y, F), num, 1e-4, 1e-6, "grad")

        @check(f"{name}: hess() = численная производная вашей grad()")
        def _():
            Lo = S.make_loss(name, **par)
            e = 1e-6
            num = (Lo.grad(y, F + e) - Lo.grad(y, F - e)) / (2 * e)
            close(Lo.hess(y, F), num, 1e-4, 1e-6, "hess")

        @check(f"{name}: init_score() — минимум взвешенной потери")
        def _():
            Lo = S.make_loss(name, **par)
            c = float(Lo.init_score(y, w))
            fobj = lambda t: float(np.sum(w * formula(name, par, y, np.full(n, t))) / w.sum())  # noqa: E731
            lo, hi = (float(y.min()), float(y.max())) if name in ("squared", "quantile", "pseudohuber") \
                else (-10.0, 10.0)
            copt = golden_min(fobj, lo, hi)
            assert fobj(c) <= fobj(copt) + 1e-7 * (1 + abs(fobj(copt))), \
                f"потеря в init_score={c:.6g}: {fobj(c):.10g}, а в {copt:.6g}: {fobj(copt):.10g}"

        @check(f"{name}: transform()")
        def _():
            close(S.make_loss(name, **par).transform(F), transform_ref(name, F), what="transform")

    @check("Binner: мало уникальных значений -> бин на значение")
    def _():
        vals = np.array([-3.0, -1.0, 0.0, 2.5, 7.0])
        X = np.column_stack([np.tile(vals, 20), np.repeat(vals, 20)])
        b = S.Binner(max_bins=16).fit(X)
        B = np.asarray(b.transform(X))
        assert list(b.n_bins_) == [5, 5], f"n_bins_={list(b.n_bins_)}, ожидалось [5, 5]"
        assert np.array_equal(B[:5, 0], np.arange(5)), f"значения {vals} -> бины {B[:5, 0]}"

    @check("Binner: квантильные бины, порядок, новые данные")
    def _():
        X = rng.normal(size=(5000, 2))
        b = S.Binner(max_bins=32).fit(X)
        assert all(20 <= k <= 32 for k in b.n_bins_), f"n_bins_={list(b.n_bins_)} при max_bins=32"
        Xn = np.sort(rng.uniform(-5, 5, size=(1000, 2)), axis=0)
        B = np.asarray(b.transform(Xn))
        assert np.all(np.diff(B, axis=0) >= 0), "порядок значений не сохраняется"
        assert B.min() >= 0 and B[:, 0].max() <= b.n_bins_[0] - 1, "номер бина вне диапазона"

    @check("build_histogram")
    def _():
        bins = rng.integers(0, 7, 100)
        g, h = rng.normal(size=100), rng.uniform(size=100)
        G, H = S.build_histogram(bins, g, h, 7)
        close(G, np.bincount(bins, g, 7), what="G")
        close(H, np.bincount(bins, h, 7), what="H")

    @check("leaf_value")
    def _():
        close(float(S.leaf_value(-6.0, 2.0, 1.0)), 2.0, what="leaf_value(-6, 2, 1)")

    @check("find_best_split: примеры")
    def _():
        G1, H1 = np.array([-4.0, -2.0, 1.0, 3.0, 5.0]), np.array([2.0, 1.0, 1.5, 2.0, 1.0])
        G2, H2 = np.array([3.0, -1.0, -6.0, 2.0, 0.5, 4.0]), np.array([1.0, 0.5, 2.0, 1.0, 0.2, 3.0])
        cases = [((G1, H1, 1.0, 0.0, 1.0), (1, 11.334224598930481)),
                 ((G1, H1, 1.0, 0.0, 3.5), (None, 0.0)),
                 ((G2, H2, 0.5, 0.2, 0.0), (2, 5.91358329008822)),
                 ((np.ones(3), np.ones(3), 1.0, 0.0, 1.0), (None, 0.0)),
                 ((np.array([-5.0, 5.0]), np.ones(2), 1.0, 100.0, 0.0), (None, 0.0))]
        for args, (t, g) in cases:
            r = S.find_best_split(*args)
            if t is None:
                assert r[0] is None, f"для {args} ожидалось (None, 0.0), получено {r}"
            else:
                assert r[0] == t and abs(r[1] - g) < 1e-9, f"для {args} ожидалось {(t, g)}, получено {r}"

    X, f = synth(rng, 3000)
    ysq = 2 * f + rng.normal(0, 0.5, 3000)

    @check("GBDT(squared): обучение уменьшает потерю, атрибуты на месте")
    def _():
        m = S.GBDT(n_estimators=30, max_depth=4, learning_rate=0.3, max_bins=64).fit(X, ysq)
        p = np.asarray(m.predict(X))
        assert p.shape == (3000,), f"predict вернул форму {p.shape}"
        tr = list(m.evals_result_["train"])
        assert len(tr) == 30 and len(m.trees_) == 30, "должно быть 30 деревьев и 30 значений потерь"
        assert tr[-1] < 0.3 * tr[0], f"потеря упала слабо: {tr[0]:.3f} -> {tr[-1]:.3f}"
        close(m.init_score_, ysq.mean(), what="init_score_")
        close(m.predict(X), m.predict_raw(X), what="predict = predict_raw для squared")

    @check("GBDT: early stopping и eval_set")
    def _():
        m = S.GBDT(n_estimators=300, max_depth=6, learning_rate=0.7, max_bins=64,
                   early_stopping_rounds=5).fit(X[:1500], ysq[:1500], eval_set=(X[1500:], ysq[1500:]))
        va = list(m.evals_result_["valid"])
        b = int(m.best_iteration_)
        assert len(va) < 300, "ранняя остановка не сработала"
        assert int(np.argmin(va)) + 1 == b, "best_iteration_ не соответствует минимуму valid"
        assert len(va) == b + 5, "остановка должна происходить через 5 итераций без улучшения"
        assert len(m.trees_) == b, "после остановки должно остаться best_iteration_ деревьев"

    @check(f"GBDT({L_name}): обучение на функции потерь варианта")
    def _():
        yv = y_for(L_name, L_par, f, rng)
        m = S.GBDT(loss=L_name, loss_params=L_par, n_estimators=40, max_depth=4, max_bins=64).fit(X, yv)
        p = np.asarray(m.predict(X), float)
        assert np.all(np.isfinite(p)), "nan/inf в прогнозах"
        tr = list(m.evals_result_["train"])
        assert tr[-1] < tr[0], f"потеря не уменьшилась: {tr[0]:.4g} -> {tr[-1]:.4g}"
        return f"train loss {tr[0]:.4g} -> {tr[-1]:.4g}"

    @check("GBDT: веса объектов = повтор объектов")
    def _():
        Xi = rng.integers(0, 6, size=(300, 3)).astype(float)
        yi = Xi[:, 0] - Xi[:, 1] * Xi[:, 2] / 5 + rng.normal(size=300)
        w = rng.integers(1, 4, 300)
        par = dict(n_estimators=5, max_depth=3, learning_rate=0.5)
        a = S.GBDT(**par).fit(Xi, yi, sample_weight=w.astype(float)).predict(Xi)
        b = S.GBDT(**par).fit(np.repeat(Xi, w, axis=0), np.repeat(yi, w)).predict(Xi)
        close(a, b, 1e-6, 1e-8, "прогнозы")

    tw = V["twist"]
    if tw == "monotone":
        @check("monotone: find_best_split с ограничениями")
        def _():
            G, H = np.array([-4.0, 2.0, -3.0, 5.0]), np.ones(4)
            cases = [((1, -np.inf, np.inf), (None, 0.0)), ((-1, -np.inf, np.inf), (2, 9.375)),
                     ((1, -0.5, 0.5), (None, 0.0)), ((0, -0.5, 0.5), (2, 4.25))]
            for (mono, lo, up), (t, g) in cases:
                r = S.find_best_split(G, H, 1.0, 0.0, 0.0, monotone=mono, lower=lo, upper=up)
                ok = (r[0] is None) if t is None else (r[0] == t and abs(r[1] - g) < 1e-9)
                assert ok, f"monotone={mono}, [{lo}, {up}]: ожидалось {(t, g)}, получено {r}"

        @check("monotone: прогноз монотонен")
        def _():
            yy = ysq + 1.5 * np.sin(3 * X[:, 0])
            m = S.GBDT(n_estimators=30, max_depth=4, max_bins=64,
                       monotone_constraints=[1, 0, 0, -1, 0]).fit(X, yy)
            grid = np.linspace(-2, 2, 30)
            for j, s in [(0, 1), (3, -1)]:
                Xg = np.repeat(X[:20], 30, axis=0)
                Xg[:, j] = np.tile(grid, 20)
                P = np.asarray(m.predict(Xg)).reshape(20, 30)
                assert np.all(np.diff(P, axis=1) * s >= -1e-9), f"нарушена монотонность по признаку {j}"
    elif tw == "missing":
        @check("missing: find_best_split_missing на примерах")
        def _():
            G, H = np.array([-4.0, -2.0, 1.0, 3.0]), np.ones(4)
            cases = [((G, H, -6.0, 2.0), (1, 12.495238095238095, True)),
                     ((G, H, 6.0, 2.0), (1, 14.857142857142858, False)),
                     ((np.ones(2), np.ones(2), -8.0, 2.0), (1, 7.7333333333333325, False)),
                     ((G, H, 0.0, 0.0), (1, 8.266666666666666, True))]
            for args, exp in cases:
                r = S.find_best_split_missing(*args, 1.0, 0.0, 1.0)
                ok = r[0] == exp[0] and abs(r[1] - exp[1]) < 1e-9 and bool(r[2]) == exp[2]
                assert ok, f"для G_nan={args[2]}, H_nan={args[3]} ожидалось {exp}, получено {r}"

        @check("missing: обучение и прогноз с NaN")
        def _():
            Xm = X.copy()
            miss = rng.random(len(Xm)) < 0.3
            Xm[miss, 0] = np.nan
            yy = ysq + 2.0 * miss
            m = S.GBDT(n_estimators=30, max_depth=4, max_bins=64).fit(Xm, yy)
            p = np.asarray(m.predict(Xm))
            assert np.all(np.isfinite(p)), "nan в прогнозе"
            assert p[miss].mean() - p[~miss].mean() > 1.0, "модель не использует информацию о пропусках"
    elif tw == "categorical":
        @check("categorical: ordered_target_statistics на примере")
        def _():
            r = S.ordered_target_statistics(np.array([0, 1, 0, 0, 1.0]), np.array([1, 2, 3, 4, 5.0]),
                                            np.array([4, 3, 2, 1, 0]), 3.0, 1.0)
            close(r, [10 / 3, 4.0, 3.5, 3.0, 3.0], what="ts")

        @check("categorical: обучение с cat_features и новая категория")
        def _():
            c = rng.integers(0, 50, 3000)
            eff = rng.normal(size=50)
            Xc = np.column_stack([c.astype(float), X[:, :2]])
            yy = 2 * eff[c] + X[:, 0] + rng.normal(0, 0.3, 3000)
            m = S.GBDT(n_estimators=40, max_depth=4, cat_features=[0],
                       cat_prior_weight=V["twist_params"].get("prior_weight", 1.0), random_state=0).fit(Xc, yy)
            Xn = Xc[:10].copy()
            Xn[:, 0] = 999
            assert np.all(np.isfinite(m.predict(Xn))), "nan для новой категории"
            tr = list(m.evals_result_["train"])
            assert tr[-1] < 0.5 * tr[0], "модель не использует категориальный признак"
    elif tw == "lossguide":
        @check("lossguide: число листьев = max_leaves")
        def _():
            k = int(V["twist_params"].get("max_leaves", 15))
            m = S.GBDT(n_estimators=1, learning_rate=1.0, grow_policy="lossguide", max_leaves=k,
                       max_depth=None, max_bins=64).fit(X, ysq)
            u = len(np.unique(np.round(np.asarray(m.predict_raw(X)), 12)))
            assert u == k, f"в дереве {u} листьев, ожидалось {k}"
    elif tw == "goss":
        @check("goss: состав выборки и веса")
        def _():
            g = np.array([0.1, -5.0, 0.2, 3.0, -0.3, 0.05, 4.0, -0.01, 0.6, 0.7])
            idx, w = S.goss_sample(g, 0.2, 0.3, np.random.default_rng(0))
            idx, w = np.asarray(idx), np.asarray(w, float)
            assert len(idx) == 5 and len(set(idx.tolist())) == 5, f"ожидалось 5 разных индексов, получено {idx}"
            top = {1, 6}
            for i, wi in zip(idx, w):
                exp = 1.0 if i in top else (1 - 0.2) / 0.3
                assert abs(wi - exp) < 1e-12, f"объект {i}: вес {wi}, ожидался {exp}"
            assert top <= set(idx.tolist()), "в выборку должны попасть объекты 1 и 6 (наибольший |g|)"

        @check("goss: обучение")
        def _():
            tp = V["twist_params"]
            m = S.GBDT(n_estimators=30, max_depth=4, max_bins=64, goss_top_rate=tp.get("top_rate", 0.2),
                       goss_other_rate=tp.get("other_rate", 0.1), random_state=0).fit(X, ysq)
            tr = list(m.evals_result_["train"])
            assert tr[-1] < 0.5 * tr[0], "потеря почти не уменьшилась"

    report()


def report():
    ok = sum(r[0] for r in results)
    for passed, name, msg in results:
        print(f"[{'OK ' if passed else 'НЕТ'}] {name}" + (f" — {msg}" if msg else ""))
    print(f"\nПройдено {ok} из {len(results)}. Скрытые тесты проверяют больше: сравнение с "
          f"эталоном, скорость, воспроизводимость, крайние случаи.")


if __name__ == "__main__":
    main()
