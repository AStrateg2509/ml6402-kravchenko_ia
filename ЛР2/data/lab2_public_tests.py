#!/usr/bin/env python3
"""Публичные тесты ЛР2 для самопроверки.

    python lab2_public_tests.py lab2_<номер_зачётки>.py

Проверяют формат файла, небольшие примеры, посчитанные вручную, и свойства
(монотонность калибровки, оптимальность параметров, покрытие). Прохождение публичных
тестов НЕ гарантирует прохождение скрытых: там другие данные и сравнение с эталоном.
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
CALIBRATORS = ["platt", "isotonic", "histogram", "beta", "venn_abers"]
CONFORMAL = ["normalized", "cv_plus", "aps", "mondrian", "weighted", "aci"]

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
        if time.perf_counter() - t0 > 30:
            results[-1] = (results[-1][0], results[-1][1], results[-1][2] + " (больше 30 с)")
        return fn
    return deco


def close(a, b, tol=1e-9, what=""):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: форма {a.shape}, ожидалась {b.shape}"
    same_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    fa, fb = np.where(same_inf, 0, a), np.where(same_inf, 0, b)
    bad = ~(np.abs(fa - fb) <= tol * (1 + np.abs(fb)))
    if bad.any():
        k = int(np.argmax(bad))
        raise AssertionError(f"{what}: {float(a.flat[k])} вместо {float(b.flat[k])}")


def boolmat(a, b, what):
    a = np.asarray(a)
    assert a.dtype == bool, f"{what}: нужен булев массив, получен {a.dtype}"
    assert a.shape == np.shape(b), f"{what}: форма {a.shape}, ожидалась {np.shape(b)}"
    assert np.array_equal(a, np.asarray(b)), f"{what}: получено {a.astype(int).tolist()}, " \
                                            f"ожидалось {np.asarray(b).astype(int).tolist()}"


def sig(z):
    return 1 / (1 + np.exp(-z))


def calib_data(rng, n):
    z = rng.normal(0, 1.6, size=n)
    y = (rng.random(n) < sig(0.55 * z + 0.9 * np.tanh(z) - 0.5)).astype(float)
    return np.clip(sig(z), 1e-4, 1 - 1e-4), y


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    path = sys.argv[1]
    tree = ast.parse(open(path, encoding="utf-8").read())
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
        assert isinstance(V, dict) and V.get("calibrator") in CALIBRATORS and \
            V.get("conformal") in CONFORMAL and "alpha" in V.get("conformal_params", {}), \
            "VARIANT должен совпадать со словарём из карточки варианта"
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
        if f"lab2_{sid}" not in path:
            return f"совет: назовите файл lab2_{sid}.py"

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
        assert t_imp < 5, f"импорт занял {t_imp:.1f} с"
        assert out.getvalue() == "", "при импорте файл что-то печатает"

    y6 = np.array([0, 1, 1, 0, 1, 1.0])
    p6 = np.array([0.05, 0.15, 0.55, 0.62, 0.95, 1.0])

    @check("reliability_curve и ece на примере")
    def _():
        mp, fp, cnt = S.reliability_curve(y6, p6, n_bins=4, strategy="uniform")
        close(mp, [0.1, 0.585, 0.975], what="uniform: среднее p")
        close(fp, [0.5, 0.5, 1.0], what="uniform: доля y=1")
        close(cnt, [2, 2, 2], what="uniform: число объектов")
        mp, fp, cnt = S.reliability_curve(y6, p6, n_bins=4, strategy="quantile")
        close(mp, [0.1, 0.585, 0.95, 1.0], what="quantile: среднее p")
        close(cnt, [2, 2, 1, 1], what="quantile: число объектов")
        close(float(S.ece(y6, p6, n_bins=4)), 0.17, what="ece")

    @check("conformal_quantile на примерах")
    def _():
        close(float(S.conformal_quantile(np.array([3, 1, 2, 5, 4.0]), 0.2)), 5.0, what="n=5, α=0.2")
        close(float(S.conformal_quantile(np.array([3, 1, 2, 5, 4.0]), 0.5)), 3.0, what="n=5, α=0.5")
        close(float(S.conformal_quantile(np.array([3, 1, 2, 5, 4.0]), 0.1)), np.inf, what="n=5, α=0.1 (k > n)")
        close(float(S.conformal_quantile(np.arange(9.0), 0.1)), 8.0, what="n=9, α=0.1 (граничный случай)")

    @check("split_conformal_interval и cqr_interval на примерах")
    def _():
        lo, hi = S.split_conformal_interval(np.array([1, 2, 3, 4.0]), np.array([1.5, 2, 2, 5.0]),
                                            np.array([0, 10.0]), 0.2)
        close(lo, [-1, 9], what="split lo")
        close(hi, [1, 11], what="split hi")
        lo, hi = S.cqr_interval(np.array([1, 2, 3, 4.0]), np.array([0, 2.5, 2, 3.0]), np.array([2, 3, 2.5, 5.0]),
                                np.array([0, 1.0]), np.array([1, 3.0]), 0.2)
        close(lo, [-0.5, 0.5], what="cqr lo")
        close(hi, [1.5, 3.5], what="cqr hi")

    @check("lac_sets на примере")
    def _():
        Pc = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.3, 0.3, 0.4], [0.5, 0.4, 0.1]])
        Pt = np.array([[0.5, 0.45, 0.05], [0.2, 0.3, 0.5]])
        boolmat(S.lac_sets(Pc, np.array([0, 1, 2, 1]), Pt, 0.25), [[1, 1, 0], [0, 0, 1]], "lac_sets")

    @check("покрытие split conformal на симуляции")
    def _():
        rng = np.random.default_rng(0)
        cov = []
        for _ in range(300):
            y = rng.normal(size=299)
            lo, hi = S.split_conformal_interval(y[:99], np.zeros(99), np.zeros(200), 0.1)
            cov.append(np.mean((y[99:] >= lo) & (y[99:] <= hi)))
        c = float(np.mean(cov))
        assert 0.885 <= c <= 0.925, f"среднее покрытие {c:.3f}, ожидалось около 0.9–0.91"
        return f"покрытие {c:.3f}"

    cal = V["calibrator"]
    cp = V.get("calibrator_params", {})
    rng = np.random.default_rng(1)

    @check(f"{cal}: пример и свойства")
    def _():
        if cal == "isotonic":
            c = S.make_calibrator("isotonic").fit(np.array([1, 2, 3, 4, 5.0]), np.array([1, 0, 1, 0, 1.0]))
            close(c.y_, [0.5, 0.5, 0.5, 0.5, 1.0], what="y_")
            close(c.predict_proba(np.array([4.5, 0, 10.0])), [0.75, 0.5, 1.0], what="predict_proba")
            c = S.make_calibrator("isotonic").fit(np.array([1, 1, 2.0]), np.array([0, 1, 1.0]))
            close(c.x_, [1, 2], what="x_ со связями")
            close(c.y_, [0.5, 1.0], what="y_ со связями")
        elif cal == "histogram":
            c = S.make_calibrator("histogram", n_bins=3, prior_weight=1.0).fit(
                np.array([.1, .2, .3, .4, .5, .6]), np.array([0, 0, 1, 0, 1, 1.0]))
            close(c.p_, [1 / 6, 0.5, 5 / 6], what="p_")
            close(c.edges_, [0.2, 0.4], what="edges_")
            close(c.predict_proba(np.array([0.2, 0.25, 0.9])), [1 / 6, 0.5, 5 / 6], what="predict_proba")
        elif cal == "venn_abers":
            c = S.make_calibrator("venn_abers").fit(np.array([1, 2, 3.0]), np.array([0, 1, 1.0]))
            p0, p1 = c.predict_interval(np.array([2.5, 0.5, 2.0]))
            close(p0, [0.5, 0.0, 0.5], what="p0")
            close(p1, [1.0, 0.5, 1.0], what="p1")
            close(c.predict_proba(np.array([2.5])), [2 / 3], what="predict_proba")
        elif cal == "platt":
            p, y = calib_data(rng, 2000)
            w = rng.uniform(0.5, 2, size=2000)
            c = S.make_calibrator("platt").fit(p, y, sample_weight=w)
            npos, nneg = w[y == 1].sum(), w[y == 0].sum()
            t = np.where(y == 1, (npos + 1) / (npos + 2), 1 / (nneg + 2))
            r = sig(c.a_ * p + c.b_) - t
            g = np.array([np.sum(w * r * p), np.sum(w * r)])
            assert np.max(np.abs(g)) < 1e-6, f"градиент в найденных (a_, b_) не нулевой: {g}"
            assert c.a_ > 0, "a_ должно быть > 0 для информативных оценок"
            close(c.predict_proba(p), sig(c.a_ * p + c.b_), what="predict_proba = σ(a s + b)")
        elif cal == "beta":
            p, y = calib_data(rng, 2000)
            c = S.make_calibrator("beta").fit(p, y)
            assert c.a_ >= 0 and c.b_ >= 0, "a_ и b_ должны быть неотрицательны"
            f1, f2 = np.log(p), -np.log(1 - p)
            r = sig(c.a_ * f1 + c.b_ * f2 + c.c_) - y
            g = [np.sum(r)] + ([np.sum(r * f1)] if c.a_ > 0 else []) + ([np.sum(r * f2)] if c.b_ > 0 else [])
            assert np.max(np.abs(g)) < 1e-6, f"градиент по свободным параметрам не нулевой: {g}"
        # общее: монотонность и диапазон
        p, y = calib_data(rng, 800)
        c = S.make_calibrator(cal, **cp).fit(p, y)
        grid = np.linspace(0, 1, 201)
        g = np.asarray(c.predict_proba(grid), float)
        assert np.all((g >= 0) & (g <= 1)), "вероятности вне [0, 1]"
        if cal != "histogram":  # гистограммная калибровка не обязана быть монотонной
            assert np.all(np.diff(g) >= -1e-12), "калибровочная функция должна быть неубывающей"

    conf = V["conformal"]

    @check(f"{conf}: пример")
    def _():
        if conf == "normalized":
            lo, hi = S.normalized_interval(np.array([1, 2, 3, 4.0]), np.ones(4), np.array([1, 2, 1, 2.0]),
                                           np.zeros(2), np.array([1, 3.0]), 0.2)
            close(lo, [-2, -6], what="lo")
            close(hi, [2, 6], what="hi")
        elif conf == "cv_plus":
            lo, hi = S.cv_plus_interval(np.array([0.5, 1.0, 0.2, 0.8, 0.3]), np.array([0, 1, 0, 1, 0]),
                                        np.array([[1.0, 2.0], [1.5, 2.5]]), 0.2)
            close(lo, [0.5, 1.5], what="lo")
            close(hi, [2.5, 3.5], what="hi")
        elif conf == "aps":
            Pc = np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7], [0.4, 0.4, 0.2]])
            Pt = np.array([[0.6, 0.3, 0.1], [0.34, 0.33, 0.33]])
            boolmat(S.aps_sets(Pc, np.array([1, 1, 0, 1]), Pt, 0.5), [[1, 0, 0], [1, 1, 0]], "aps_sets")
        elif conf == "mondrian":
            Pc = np.array([[0.8, 0.2], [0.6, 0.4], [0.3, 0.7], [0.45, 0.55], [0.9, 0.1], [0.2, 0.8]])
            Pt = np.array([[0.65, 0.35], [0.5, 0.5]])
            boolmat(S.mondrian_sets(Pc, np.array([0, 0, 1, 1, 0, 1]), Pt, 0.25), [[1, 0], [0, 0]], "mondrian_sets")
        elif conf == "weighted":
            lo, hi = S.weighted_conformal_interval(np.array([1, 2, 3, 4.0]), np.zeros(4), np.array([1, 1, 2, 1.0]),
                                                   np.zeros(2), np.array([0.5, 10.0]), 0.2)
            close(lo, [-4, -np.inf], what="lo")
            close(hi, [4, np.inf], what="hi")
        elif conf == "aci":
            lo, hi, al = S.aci_intervals(np.array([0, 1, 0, 3, 0, 0.5]), np.zeros(6), 0.3, 0.2, 3)
            close(hi, [np.inf, np.inf, 1, 1, 3, 3], what="hi")
            close(lo, [-np.inf, -np.inf, -1, -1, -3, -3], what="lo")
            close(al, [0.3, 0.36, 0.42, 0.48, 0.34, 0.4], what="alphas")

    @check(f"{conf}: покрытие на простой симуляции")
    def _():
        a = float(V["conformal_params"]["alpha"])
        r = np.random.default_rng(2)
        covs = []
        for _ in range(100):
            if conf in ("aps", "mondrian"):
                P = r.dirichlet(np.ones(4), size=600)
                yy = np.array([r.choice(4, p=pp) for pp in P])
                fn = S.aps_sets if conf == "aps" else S.mondrian_sets
                sets = np.asarray(fn(P[:300], yy[:300], P[300:], a))
                covs.append(np.mean(sets[np.arange(300), yy[300:]]))
                continue
            y = r.normal(size=600)
            if conf == "normalized":
                lo, hi = S.normalized_interval(y[:300], np.zeros(300), np.ones(300), np.zeros(300), np.ones(300), a)
            elif conf == "cv_plus":
                f = np.arange(300) % 5
                lo, hi = S.cv_plus_interval(np.abs(y[:300]), f, np.zeros((5, 300)), a)
            elif conf == "weighted":
                lo, hi = S.weighted_conformal_interval(y[:300], np.zeros(300), np.ones(300),
                                                       np.zeros(300), np.ones(300), a)
            else:
                lo, hi, _ = S.aci_intervals(y, np.zeros(600), a, 0.01, 200)
                lo, hi = lo[300:], hi[300:]
            covs.append(np.mean((y[300:] >= lo) & (y[300:] <= hi)))
        c = float(np.mean(covs))
        assert c >= 1 - a - 0.02, f"покрытие {c:.3f}, ожидалось не меньше {1 - a:.2f}"
        return f"покрытие {c:.3f} при 1-α={1 - a:.2f}"

    report()


def report():
    ok = sum(r[0] for r in results)
    for passed, name, msg in results:
        print(f"[{'OK ' if passed else 'НЕТ'}] {name}" + (f" — {msg}" if msg else ""))
    print(f"\nПройдено {ok} из {len(results)}. Скрытые тесты проверяют больше: совпадение с эталоном "
          f"на случайных данных, веса, связи, крайние случаи.")


if __name__ == "__main__":
    main()
