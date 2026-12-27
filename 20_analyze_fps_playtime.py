import importlib
import os
from datetime import date

import numpy as np
import pandas as pd
from scipy import stats

import stats_utils

keyness = importlib.import_module("17_analyze_fps_keyness")

OUTPUT_DIR = "data/topics/insights"
REC = "Recommended"
MIN_TITLE_REVIEWS = 50
TOP_SHARE = 0.2
DATE_BINS = 3
LENGTH_BINS = 5
TOP_N = 25


def mark_top(df, share=TOP_SHARE, by=("appid",)):
    # 境目と同じプレイ時間のレビューは上位に入れるため、上位は share より少し多くなることがある
    limit = df.groupby(list(by))["playtime"].transform(lambda x: x.quantile(1 - share))
    return df["playtime"] >= limit


def select_titles(fps, min_reviews=MIN_TITLE_REVIEWS):
    return fps[fps.groupby("appid")["appid"].transform("size") >= min_reviews].copy()


def stratified_odds_ratios(flags, top, strata, titles):
    # 層ごとの2×2表をまとめた Mantel-Haenszel のオッズ比。1 より大きければ上位で多い
    # flags は レビュー×項目 の 0/1 の表。信頼区間はゲーム単位の再標本化で求める
    x = flags.to_numpy(dtype=float)
    top = np.asarray(top, dtype=bool)
    codes, _ = pd.factorize(strata)
    n_strata = codes.max() + 1

    def total(values):
        out = np.zeros((n_strata, values.shape[1]))
        np.add.at(out, codes, values)
        return out

    a = total(x * top[:, None])
    c = total(x * ~top[:, None])
    n1 = np.bincount(codes, top, n_strata)[:, None]
    n0 = np.bincount(codes, ~top, n_strata)[:, None]
    n = n1 + n0
    b, d, m1 = n1 - a, n0 - c, a + c
    num, den = a * d / n, b * c / n
    variance = n1 * n0 * m1 * (n - m1) / (n**2 * np.maximum(n - 1, 1))
    expected = n1 * m1 / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = (a.sum(0) - expected.sum(0)) ** 2 / variance.sum(0)
        odds = num.sum(0) / den.sum(0)

    title_of = pd.Series(np.asarray(titles)).groupby(codes).first()
    title_codes, names = pd.factorize(title_of)
    k = len(names)
    num_t, den_t = np.zeros((k, x.shape[1])), np.zeros((k, x.shape[1]))
    np.add.at(num_t, title_codes, num)
    np.add.at(den_t, title_codes, den)
    rng = np.random.default_rng(0)
    weights = rng.multinomial(
        k, np.full(k, 1 / k), size=stats_utils.BOOTSTRAP_ITERATIONS
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = (weights @ num_t) / (weights @ den_t)
    # 上位か残りのどちらかに 1 件も出ない項目は、比を求められないため欠損にする
    low, high = np.full(x.shape[1], np.nan), np.full(x.shape[1], np.nan)
    ok = np.isfinite(odds) & (odds > 0)
    low[ok], high[ok] = np.nanquantile(boot[:, ok], [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "上位での割合(%)": x[top].mean(0) * 100,
            "残りでの割合(%)": x[~top].mean(0) * 100,
            "オッズ比": odds,
            "95%CI下限": low,
            "95%CI上限": high,
            "p値": stats.chi2.sf(chi2, df=1),
        },
        index=flags.columns,
    )


def title_distribution(df):
    records = []
    for _, g in df.groupby("appid"):
        hours, top = g["playtime"], g["top"]
        is_rec = g["recommend"] == REC
        records.append(
            {
                "タイトル": g["game_title"].iloc[0],
                "基本無料": g["is_free_to_play"].iloc[0],
                "レビュー件数": len(g),
                "推薦率(%)": is_rec.mean() * 100,
                "第1四分位(h)": hours.quantile(0.25),
                "中央値(h)": hours.median(),
                "第3四分位(h)": hours.quantile(0.75),
                "上位20%の境目(h)": hours.quantile(1 - TOP_SHARE),
                "最大(h)": hours.max(),
                "上位20%が占める時間(%)": hours[top].sum() / hours.sum() * 100,
                "上位20%の推薦率(%)": is_rec[top].mean() * 100,
                "残りの推薦率(%)": is_rec[~top].mean() * 100,
            }
        )
    return pd.DataFrame(records).sort_values("レビュー件数", ascending=False).round(1)


def attribute_flags(df):
    return pd.DataFrame(
        {
            "推薦": df["recommend"] == REC,
            "Early Access 中のレビュー": df["is_early_access"],
        }
    )


def numeric_differences(df):
    # タイトルごとに順位双列相関を求め、レビュー件数で重み付けして平均する
    records = []
    for label, col in [("文字数", "chars"), ("投稿日", "date_number")]:
        rows = []
        for _, g in df.groupby("appid"):
            r, _ = stats_utils.mann_whitney_effect(
                g.loc[g["top"], col], g.loc[~g["top"], col]
            )
            rows.append((r, len(g)))
        r, n = np.array(rows).T
        rng = np.random.default_rng(0)
        k = len(r)
        w = rng.multinomial(k, np.full(k, 1 / k), size=stats_utils.BOOTSTRAP_ITERATIONS)
        low, high = np.quantile((w @ (r * n)) / (w @ n), [0.025, 0.975])
        records.append(
            {
                "項目": label,
                "上位の中央値": df.loc[df["top"], col].median(),
                "残りの中央値": df.loc[~df["top"], col].median(),
                "効果量r (上位−残り)": (r * n).sum() / n.sum(),
                "95%CI下限": low,
                "95%CI上限": high,
            }
        )
    result = pd.DataFrame(records).set_index("項目").round(3).astype(object)
    # 投稿日は通し番号のままでは読めないため、日付に戻す
    for col in ("上位の中央値", "残りの中央値"):
        day = int(result.loc["投稿日", col])
        result.loc["投稿日", col] = date.fromordinal(day).isoformat()
    return result


def term_flags(df, terms):
    # 問い 1 と同じ条件 (件数・作品数・1 作品への集中) を満たす語だけを使う
    use = terms[terms["review_id"].isin(df["review_id"])]
    by_title = use.groupby(["term", "appid"]).size()
    count = by_title.groupby("term").sum()
    keep = count.index[
        (count >= keyness.MIN_REVIEWS)
        & (by_title.groupby("term").size() >= keyness.MIN_TITLES)
        & (by_title.groupby("term").max() / count * 100 < keyness.MAX_TOP_TITLE_SHARE)
    ]
    use = use[use["term"].isin(keep)]
    table = pd.crosstab(use["review_id"], use["term"]).clip(upper=1)
    return table.reindex(df["review_id"], fill_value=0)


def compare(df, terms):
    top, titles = df["top"].to_numpy(), df["appid"].to_numpy()
    strata = df["stratum"].to_numpy()
    attributes = stratified_odds_ratios(attribute_flags(df), top, strata, titles)
    words = stratified_odds_ratios(term_flags(df, terms), top, strata, titles)
    words["p値 (Holm補正)"] = stats_utils.holm_adjust(words["p値"])
    return attributes, words


def variants(fps):
    # 主な設定と、頑健さを確かめる設定
    def build(
        data,
        share=TOP_SHARE,
        min_reviews=MIN_TITLE_REVIEWS,
        by=("appid",),
        same_length=False,
    ):
        out = select_titles(data, min_reviews)
        if "date_bin" in by:
            order = out.groupby("appid")["date_number"].rank(method="first", pct=True)
            out["date_bin"] = np.ceil(order * DATE_BINS).astype(int)
        out["top"] = mark_top(out, share, by)
        out["stratum"] = out[list(by)].astype(str).agg("/".join, axis=1)
        if same_length:
            # 長いレビューほど多くの語が出るため、同じタイトルの近い長さのレビューどうしで比べる
            order = out.groupby("appid")["chars"].rank(method="first", pct=True)
            length_bin = np.ceil(order * LENGTH_BINS).astype(int).astype(str)
            out["stratum"] += "/" + length_bin
        return out

    return {
        "主な設定": build(fps),
        "上位10%": build(fps, share=0.1),
        "上位30%": build(fps, share=0.3),
        "30件以上": build(fps, min_reviews=30),
        "100件以上": build(fps, min_reviews=100),
        "Early Accessを除く": build(fps[~fps["is_early_access"]]),
        "投稿日をそろえる": build(fps, by=("appid", "date_bin")),
        "文字数をそろえる": build(fps, same_length=True),
        "推薦のみ": build(fps[fps["recommend"] == REC]),
        "非推薦のみ": build(fps[fps["recommend"] != REC]),
    }


def main():
    reviews = pd.read_parquet(keyness.REVIEWS_PARQUET)
    fps = reviews[reviews["group"] == keyness.FPS].copy()
    fps["is_early_access"] = fps["early_access_review"].notna()
    fps["chars"] = fps["review"].str.len()
    fps["date_number"] = pd.to_datetime(fps["post_date"], errors="coerce").map(
        lambda x: x.toordinal() if pd.notna(x) else np.nan
    )
    print("投稿日を読めないレビュー:", int(fps["date_number"].isna().sum()))
    tokens = pd.read_parquet(
        keyness.TOKENS_PARQUET,
        columns=["review_id", "surface", "pos1", "pos2"],
        filters=[("review_id", "in", fps["review_id"].tolist())],
    )
    terms = keyness.build_terms(tokens, fps)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    attribute_rows, word_tables = [], {}
    for name, df in variants(fps).items():
        attributes, words = compare(df, terms)
        attributes.insert(0, "設定", name)
        attributes.insert(1, "タイトル数", df["appid"].nunique())
        attributes.insert(2, "上位の件数", int(df["top"].sum()))
        attributes.insert(3, "残りの件数", int((~df["top"]).sum()))
        attribute_rows.append(attributes)
        word_tables[name] = words
        if name == "主な設定":
            main_df = df

    distribution = title_distribution(main_df)
    numeric = numeric_differences(main_df)
    attributes = pd.concat(attribute_rows).rename_axis("項目").round(4)
    words = word_tables["主な設定"].copy()
    checks = [n for n in word_tables if n not in ("主な設定", "推薦のみ", "非推薦のみ")]

    def side(name):
        # 比が 0 の語でも向きを比べられるよう、対数を使わずに 1 との差で見る
        return np.sign(word_tables[name]["オッズ比"].reindex(words.index) - 1)

    direction = side("主な設定")
    same = pd.DataFrame({n: side(n) == direction for n in checks})
    words["ほかの設定でも同じ向き"] = same.all(axis=1)
    matched = word_tables["文字数をそろえる"].reindex(words.index)
    words["オッズ比 (文字数をそろえる)"] = matched["オッズ比"]
    words["p値 (文字数をそろえる、Holm補正)"] = matched["p値 (Holm補正)"]
    for n in ("投稿日をそろえる", "推薦のみ", "非推薦のみ"):
        words[f"オッズ比 ({n})"] = word_tables[n]["オッズ比"].reindex(words.index)
    words = words.sort_values("p値").round(4)

    for name, table, index in [
        ("fps_playtime_by_title", distribution, False),
        ("fps_playtime_top20_attributes", attributes, True),
        ("fps_playtime_top20_numeric", numeric, True),
        ("fps_playtime_top20_terms", words, True),
    ]:
        table.to_csv(
            os.path.join(OUTPUT_DIR, f"{name}.csv"), index=index, encoding="utf-8-sig"
        )

    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(distribution.to_string(index=False))
    print(numeric.to_string())
    print(attributes.to_string())
    robust = words[(words["p値 (Holm補正)"] < 0.05) & words["ほかの設定でも同じ向き"]]
    strict = robust[robust["p値 (文字数をそろえる、Holm補正)"] < 0.05]
    print("調べた語", len(words), "補正後に有意で向きも同じ語", len(robust))
    print("文字数をそろえても有意な語", len(strict))
    below = words["オッズ比 (文字数をそろえる)"] < 1
    print("文字数をそろえると残りの側で多い語の割合", round(below.mean(), 3))
    print(words[below].head(10).to_string())
    print(robust.head(TOP_N * 2).to_string())


if __name__ == "__main__":
    main()
