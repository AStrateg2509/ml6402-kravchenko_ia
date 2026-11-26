"""Учебный пример гистограммного градиентного бустинга."""
import heapq

import numpy as np
from scipy.optimize import brentq

STUDENT_ID = "2024-00034"
VARIANT = {"loss": "pseudohuber", "loss_params": {"delta": 2.0},
           "twist": "lossguide", "twist_params": {"max_leaves": 20}}


class Loss:
    def transform(self, raw):
        return np.asarray(raw, dtype=float)


class SquaredLoss(Loss):
    def loss(self, y, raw):
        return 0.5 * np.subtract(raw, y)**2

    def grad(self, y, raw):
        return np.subtract(raw, y)

    def hess(self, y, raw):
        return np.ones_like(raw, dtype=float)

    def init_score(self, y, sample_weight=None):
        return np.average(y, weights=sample_weight)


class PseudoHuber(Loss):
    def __init__(self, delta=2):
        if delta <= 0:
            raise ValueError("delta must be positive")
        self.delta = delta

    def loss(self, y, raw):
        r = np.subtract(raw, y)
        return r * (r / (1 + np.hypot(1, r / self.delta)))

    def grad(self, y, raw):
        r = np.subtract(raw, y)
        return r / np.hypot(1, r / self.delta)

    def hess(self, y, raw):
        return np.hypot(1, np.subtract(raw, y) / self.delta)**-3

    def init_score(self, y, sample_weight=None):
        def derivative(c):
            return np.average(self.grad(y, c), weights=sample_weight)
        return brentq(derivative, np.min(y), np.max(y))


def make_loss(name, **params):
    if name == "squared":
        return SquaredLoss()
    if name == "pseudohuber":
        return PseudoHuber(**params)
    raise ValueError(name)


class Binner:
    def __init__(self, max_bins=255):
        self.max_bins = max_bins

    def fit(self, X):
        self.edges_ = []
        for column in np.asarray(X, float).T:
            finite = column[~np.isnan(column)]
            unique = np.unique(finite)
            if len(unique) <= self.max_bins:
                cuts = unique[:-1]/2 + unique[1:]/2
            else:
                cuts = np.unique(np.quantile(finite, np.arange(1, self.max_bins)/self.max_bins))
                cuts = cuts[cuts < unique[-1]]
            self.edges_.append(cuts)
        self.n_bins_ = [len(edges) + 1 for edges in self.edges_]
        return self

    def transform(self, X):
        return np.column_stack([np.searchsorted(cuts, col)
                                for cuts, col in zip(self.edges_, np.asarray(X).T)])


def build_histogram(bins, grad, hess, n_bins):
    return (np.bincount(bins, weights=grad, minlength=n_bins),
            np.bincount(bins, weights=hess, minlength=n_bins))


def leaf_value(G, H, reg_lambda):
    return -G / (H + reg_lambda) if H + reg_lambda > 0 else 0.


def find_best_split(G_hist, H_hist, reg_lambda, gamma, min_child_weight,
                    monotone=0, lower=-np.inf, upper=np.inf):
    G, H = np.cumsum(G_hist), np.cumsum(H_hist)
    gl, hl = G[:-1], H[:-1]
    gr, hr = G[-1] - gl, H[-1] - hl
    valid = (hl > 0) & (hr > 0) & (hl >= min_child_weight) & (hr >= min_child_weight)
    if not valid.any():
        return None, 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = .5 * (gl**2/(hl+reg_lambda) + gr**2/(hr+reg_lambda)
                     - G[-1]**2/(H[-1]+reg_lambda)) - gamma
    gain[~valid] = -np.inf
    t = int(np.argmax(gain))
    return (t, gain[t]) if gain[t] > 0 else (None, 0.)


def tree_predict(tree, X):
    result = np.empty(len(X))
    pending = [(0, np.arange(len(X)))]
    while pending:
        index, rows = pending.pop()
        node = tree[index]
        if len(node) == 1:
            result[rows] = node[0]
        else:
            feature, threshold, left, right = node
            mask = X[rows, feature] <= threshold
            pending.extend([(left, rows[mask]), (right, rows[~mask])])
    return result


class GBDT:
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

    def _tree(self, X, g, h, rows):
        nodes, queue = [], []

        def add(rows, depth):
            index = len(nodes)
            grad, hess = g[rows], h[rows]
            nodes.append((leaf_value(grad.sum(), hess.sum(), self.reg_lambda),))
            if self.max_depth is not None and depth >= self.max_depth:
                return index
            best = 0.
            for feature, count in enumerate(self.binner_.n_bins_):
                hist = build_histogram(X[rows, feature], grad, hess, count)
                threshold, gain = find_best_split(*hist, self.reg_lambda, self.gamma,
                                                  self.min_child_weight)
                if gain > best:
                    best, split = gain, (feature, threshold)
            if best > 0:
                priority = -best if self.grow_policy == "lossguide" else depth
                heapq.heappush(queue, (priority, index, split, rows, depth))
            return index

        add(rows, 0)
        limit = self.max_leaves if self.grow_policy == "lossguide" else None
        while queue and (limit is None or (len(nodes) + 1)//2 < limit):
            _, index, (feature, threshold), rows, depth = heapq.heappop(queue)
            mask = X[rows, feature] <= threshold
            left = add(rows[mask], depth + 1)
            right = add(rows[~mask], depth + 1)
            nodes[index] = (feature, threshold, left, right)
        return nodes

    def fit(self, X, y, sample_weight=None, eval_set=None):
        rng = np.random.default_rng(self.random_state)
        self.loss_ = make_loss(self.loss, **(self.loss_params or {}))
        self.binner_ = Binner(self.max_bins).fit(X)
        bins = self.binner_.transform(X)
        self.init_score_ = (self.loss_.init_score(y, sample_weight)
                            if self.base_score is None else self.base_score)
        raw = np.full(len(y), self.init_score_, dtype=float)
        weights = 1 if sample_weight is None else np.asarray(sample_weight)
        if eval_set is not None:
            valid = self.binner_.transform(eval_set[0])
            valid_raw = np.full(len(valid), self.init_score_, dtype=float)
        self.trees_ = []
        self.evals_result_ = {"train": [], "valid": []}
        self.best_iteration_ = 0
        best = np.inf
        for iteration in range(1, self.n_estimators + 1):
            rows = np.arange(len(y))
            if self.subsample < 1:
                rows = rng.choice(rows, max(1, int(len(y)*self.subsample)), replace=False)
            tree = self._tree(bins, weights*self.loss_.grad(y, raw),
                              weights*self.loss_.hess(y, raw), rows)
            self.trees_.append(tree)
            raw += self.learning_rate * tree_predict(tree, bins)
            self.evals_result_["train"].append(np.average(self.loss_.loss(y, raw), weights=sample_weight))
            if eval_set is None:
                self.best_iteration_ = iteration
                continue
            valid_raw += self.learning_rate * tree_predict(tree, valid)
            score = self.loss_.loss(eval_set[1], valid_raw).mean()
            self.evals_result_["valid"].append(score)
            if score < best:
                best, self.best_iteration_ = score, iteration
            if self.early_stopping_rounds and iteration - self.best_iteration_ >= self.early_stopping_rounds:
                break
        if eval_set is not None and self.early_stopping_rounds:
            self.trees_ = self.trees_[:self.best_iteration_]
        return self

    def predict_raw(self, X):
        bins = self.binner_.transform(X)
        raw = np.full(len(X), self.init_score_, dtype=float)
        for tree in self.trees_:
            raw += self.learning_rate * tree_predict(tree, bins)
        return raw

    def predict(self, X):
        return self.loss_.transform(self.predict_raw(X))
