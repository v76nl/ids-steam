import numpy as np
import pandas as pd
from scipy import stats

BOOTSTRAP_ITERATIONS = 1000
CONFIDENCE_LEVEL = 0.95


def holm_adjust(p_values):
    # 多重比較の補正 (Holm法)。同時に行った検定全体で第1種の誤りを抑える
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (len(p) - rank) * p[idx])
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def cluster_bootstrap_mean_ci(values, clusters, seed=0):
    # 同じゲームのレビューは似た傾向を持ち独立ではないため、
    # ゲーム単位で再標本化して平均の信頼区間を求める
    frame = pd.DataFrame({"value": values, "cluster": clusters}).dropna()
    per_cluster = frame.groupby("cluster")["value"].agg(["sum", "count"])
    n_clusters = len(per_cluster)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        n_clusters, np.full(n_clusters, 1 / n_clusters), size=BOOTSTRAP_ITERATIONS
    )
    boot_means = (weights @ per_cluster["sum"].to_numpy()) / (
        weights @ per_cluster["count"].to_numpy()
    )
    alpha = 1 - CONFIDENCE_LEVEL
    low, high = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return frame["value"].mean(), low, high


def spearman_with_ci(x, y):
    # 順位相関とその信頼区間 (Fisherのz変換による近似)
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(frame)
    rho, p_value = stats.spearmanr(frame["x"], frame["y"])
    z = np.arctanh(rho)
    half_width = stats.norm.ppf(0.5 + CONFIDENCE_LEVEL / 2) / np.sqrt(n - 3)
    return rho, np.tanh(z - half_width), np.tanh(z + half_width), p_value, n


def mann_whitney_effect(a, b):
    # 2群の分布の差の検定と効果量 (順位双列相関 r: -1〜1、0で差なし)
    a = pd.Series(a).dropna()
    b = pd.Series(b).dropna()
    result = stats.mannwhitneyu(a, b, alternative="two-sided")
    rank_biserial = 2 * result.statistic / (len(a) * len(b)) - 1
    return rank_biserial, result.pvalue


def chi_square_cramers_v(contingency):
    # 分割表の独立性の検定と効果量 (クラメールのV: 0〜1)
    chi2, p_value, dof, _ = stats.chi2_contingency(contingency)
    n = contingency.to_numpy().sum()
    k = min(contingency.shape) - 1
    return chi2, p_value, dof, np.sqrt(chi2 / (n * k))
