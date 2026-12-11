import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

import stats_utils

REVIEWS_PARQUET = "data/topics/reviews.parquet"
TOKENS_PARQUET = "data/topics/tokens.parquet"
OUTPUT_DIR = "data/topics/insights"
FPS = "FPS"
ACTION = "FPS以外のAction"
NOT_REC = "Not Recommended"
MIN_REVIEWS = 30
SENSITIVITY_MIN_REVIEWS = [30, 50, 100]
MIN_TITLES = 10
# 語を含むレビューのうち、1 作品のレビューがこの割合以上を占める語は、作品固有の語として除く
MAX_TOP_TITLE_SHARE = 50
# タイトル均等の平均では、レビューが少ないタイトルの出現率が大きくぶれるため除く
MIN_TITLE_REVIEWS_FOR_WEIGHTING = 10
TOP_N = 30
EXAMPLES_PER_TERM = 3
SNIPPET_CHARS = 60


def build_terms(tokens, reviews):
    # 連続する普通名詞をつないで複合名詞にし、レビューごとに1回だけ数える
    is_noun = ((tokens["pos1"] == "名詞") & (tokens["pos2"] == "普通名詞")).to_numpy()
    review_ids = tokens["review_id"].to_numpy()
    surfaces = tokens["surface"].to_numpy()
    same_review_as_prev = np.r_[False, review_ids[1:] == review_ids[:-1]]
    continues = np.r_[False, is_noun[:-1]] & same_review_as_prev
    chunk = np.cumsum(is_noun & ~continues)
    nouns = pd.DataFrame(
        {
            "chunk": chunk[is_noun],
            "review_id": review_ids[is_noun],
            "surface": surfaces[is_noun],
        }
    )
    terms = (
        nouns.groupby("chunk", sort=False)
        .agg(review_id=("review_id", "first"), term=("surface", "".join))
        .drop_duplicates(["review_id", "term"])
    )
    return terms.merge(
        reviews[["review_id", "group", "appid", "recommend"]], on="review_id"
    )


def log_likelihood_g2(a, b, n1, n2):
    # 語を含む/含まないレビュー数の2×2表の対数尤度比 (G2)。df=1 のカイ二乗分布に従う
    observed = np.stack([a, b, n1 - a, n2 - b])
    total = n1 + n2
    with_term = a + b
    expected = np.stack(
        [
            n1 * with_term / total,
            n2 * with_term / total,
            n1 * (total - with_term) / total,
            n2 * (total - with_term) / total,
        ]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        cells = np.where(observed > 0, observed * np.log(observed / expected), 0.0)
    return 2 * cells.sum(axis=0)


def title_weighted_coverage(terms, reviews, group):
    # タイトルごとの出現率を、タイトルを均等に重み付けして平均する
    sizes = reviews[reviews["group"] == group].groupby("appid").size()
    sizes = sizes[sizes >= MIN_TITLE_REVIEWS_FOR_WEIGHTING]
    # 語×タイトルの表は大きくなるため、出現した組だけで合計し、タイトル数で割る
    counts = (
        terms[(terms["group"] == group) & terms["appid"].isin(sizes.index)]
        .groupby(["term", "appid"])
        .size()
        .rename("n")
        .reset_index()
    )
    counts["share"] = counts["n"] / counts["appid"].map(sizes)
    return counts.groupby("term")["share"].sum() / len(sizes) * 100


def keyness_table(terms, reviews):
    n = reviews["group"].value_counts()
    n_fps, n_action = n[FPS], n[ACTION]
    counts = terms.groupby(["term", "group"]).size().unstack(fill_value=0)
    titles = terms.groupby(["term", "group"])["appid"].nunique().unstack(fill_value=0)
    a = counts[FPS].to_numpy(dtype=float)
    b = counts[ACTION].to_numpy(dtype=float)

    table = pd.DataFrame(index=counts.index)
    table["FPS出現レビュー数"] = counts[FPS]
    table["Action出現レビュー数"] = counts[ACTION]
    table["FPS出現率(%)"] = (a / n_fps * 100).round(2)
    table["Action出現率(%)"] = (b / n_action * 100).round(2)
    # 片方が0件でも比が出るよう、各セルに0.5を足す
    table["log2比"] = np.log2(((a + 0.5) / n_fps) / ((b + 0.5) / n_action)).round(2)
    g2 = log_likelihood_g2(a, b, n_fps, n_action)
    table["対数尤度比G2"] = g2.round(1)
    table["p値"] = stats.chi2.sf(g2, df=1)
    table["FPSの出現タイトル数"] = titles[FPS]
    table["Actionの出現タイトル数"] = titles[ACTION]
    table["方向"] = np.where(table["log2比"] > 0, "FPSで多い", "Actionで多い")

    title_names = reviews.drop_duplicates("appid").set_index("appid")["game_title"]
    for group, label in [(FPS, "FPS"), (ACTION, "Action")]:
        by_title = terms[terms["group"] == group].groupby(["term", "appid"]).size()
        top_title = by_title.groupby(level="term").idxmax().map(lambda x: x[1])
        table[f"{label}で最多のタイトル"] = top_title.map(title_names)
        table[f"{label}最多タイトルの占有率(%)"] = (
            by_title.groupby(level="term").max() / table[f"{label}出現レビュー数"] * 100
        ).round(1)
    fps_terms = terms[terms["group"] == FPS]

    fps_w = title_weighted_coverage(terms, reviews, FPS)
    action_w = title_weighted_coverage(terms, reviews, ACTION)
    table["タイトル均等のFPS出現率(%)"] = fps_w.reindex(table.index).fillna(0).round(3)
    table["タイトル均等のAction出現率(%)"] = (
        action_w.reindex(table.index).fillna(0).round(3)
    )
    table["タイトル均等のlog2比"] = np.log2(
        (table["タイトル均等のFPS出現率(%)"] + 0.01)
        / (table["タイトル均等のAction出現率(%)"] + 0.01)
    ).round(2)
    table["タイトル均等でも同じ向き"] = np.sign(
        table["タイトル均等のlog2比"]
    ) == np.sign(table["log2比"])

    # 問い2・3 の手がかりとして、FPS でその語を含むレビューの非推薦率も載せる (参考)
    not_rec = (fps_terms["recommend"].str.strip() == NOT_REC).groupby(fps_terms["term"])
    table["FPSでの非推薦率(%) (参考)"] = (not_rec.mean() * 100).round(1)
    return table


def apply_filters(table, min_reviews):
    # 多い側のグループで、出現レビュー数・出現タイトル数の下限と、1 作品への集中の上限を満たす語だけを残す
    keep = pd.Series(False, index=table.index)
    for label, direction in [("FPS", "FPSで多い"), ("Action", "Actionで多い")]:
        keep |= (
            (table["方向"] == direction)
            & (table[f"{label}出現レビュー数"] >= min_reviews)
            & (table[f"{label}の出現タイトル数"] >= MIN_TITLES)
            & (table[f"{label}最多タイトルの占有率(%)"] < MAX_TOP_TITLE_SHARE)
        )
    kept = table[keep].copy()
    kept["p値 (Holm補正)"] = stats_utils.holm_adjust(kept["p値"])
    return kept.sort_values("対数尤度比G2", ascending=False)


def top_terms(kept, direction, n=TOP_N):
    return kept[kept["方向"] == direction].head(n)


def examples(top, terms, reviews):
    # 語の読み違いを確かめるため、上位語ごとにレビューの例を、なるべく別のタイトルから取る
    text = reviews.set_index("review_id")
    rows = []
    for term in top.index:
        hits = terms[(terms["term"] == term) & (terms["group"] == FPS)]
        hits = hits.sample(frac=1, random_state=0).drop_duplicates("appid")
        for review_id in hits["review_id"].head(EXAMPLES_PER_TERM):
            r = text.loc[review_id]
            pos = max(0, r["review"].find(term))
            start = max(0, pos - SNIPPET_CHARS)
            snippet = r["review"][start : pos + len(term) + SNIPPET_CHARS]
            rows.append(
                {
                    "語": term,
                    "review_id": review_id,
                    "タイトル": r["game_title"],
                    "推薦": r["recommend"].strip(),
                    "前後の本文": snippet.replace("\n", " "),
                }
            )
    return pd.DataFrame(rows)


def sensitivity(table):
    base = set(top_terms(apply_filters(table, MIN_REVIEWS), "FPSで多い").index)
    rows = []
    for min_reviews in SENSITIVITY_MIN_REVIEWS:
        top = set(top_terms(apply_filters(table, min_reviews), "FPSで多い").index)
        rows.append(
            {
                "出現レビュー数の下限": min_reviews,
                f"上位{TOP_N}語のうち下限{MIN_REVIEWS}と共通": len(top & base),
                "下限30にない語": "、".join(sorted(top - base)),
            }
        )
    return pd.DataFrame(rows)


def save(df, name, index=True):
    path = os.path.join(OUTPUT_DIR, f"{name}.csv")
    df.to_csv(path, index=index, encoding="utf-8-sig")
    print(f"保存: {path} ({len(df)}行)")


def main():
    parser = argparse.ArgumentParser(
        description="FPS と FPS 以外の Action を比べ、FPS に特有の話題語を取り出す"
    )
    parser.parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    reviews = pd.read_parquet(REVIEWS_PARQUET)
    tokens = pd.read_parquet(
        TOKENS_PARQUET, columns=["review_id", "surface", "pos1", "pos2"]
    )
    terms = build_terms(tokens, reviews)
    del tokens

    table = keyness_table(terms, reviews)
    kept = apply_filters(table, MIN_REVIEWS)
    kept.index.name = "語"
    save(kept, "fps_keyness")

    fps_top = top_terms(kept, "FPSで多い")
    save(examples(fps_top, terms, reviews), "fps_keyness_examples", index=False)
    save(sensitivity(table), "fps_keyness_sensitivity", index=False)

    print(f"\n--- FPS で多い語 上位{TOP_N} ---")
    cols = [
        "FPS出現率(%)",
        "Action出現率(%)",
        "log2比",
        "対数尤度比G2",
        "FPSの出現タイトル数",
        "FPS最多タイトルの占有率(%)",
        "Action最多タイトルの占有率(%)",
        "タイトル均等でも同じ向き",
        "FPSでの非推薦率(%) (参考)",
    ]
    print(fps_top[cols].to_string())
    print(f"\n--- Action で多い語 上位{TOP_N} ---")
    print(top_terms(kept, "Actionで多い")[cols].to_string())
    print(
        f"\nタイトル均等で向きが変わる語 (FPSで多い上位{TOP_N}語中): "
        f"{(~fps_top['タイトル均等でも同じ向き']).sum()}"
    )


if __name__ == "__main__":
    main()
