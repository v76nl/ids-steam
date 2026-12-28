import json
import os

import pandas as pd

import data_processor as dp
import stats_utils

MAIN_EMOTIONS = ["喜び", "悲しみ", "怒り", "恐怖", "驚き", "嫌悪"]
INSIGHTS_DIR = "data/insights"
EMOTIONS_CSV = "data/japanese_steam_reviews_emotions.csv"
MAXLEN512_CSV = "data/japanese_steam_reviews_emotions_maxlen512.csv"
OUTPUT_DIR = "data/visualization"
DASHBOARD_BODY = "visualization/dashboard.html"
PAGE_SHELL = "visualization/page_shell.html"
D3_SCRIPT = "visualization/vendor/d3.v7.9.2.min.js"
STANDALONE_PAGE = "visualization/index.html"
TOP_ADJECTIVES = 30
MIN_NEGATED_REVIEWS = 1000
NEGATIVE_EMOTIONS = ["悲しみ", "怒り", "嫌悪"]
VALENCE_GROUPS = {
    "喜び": ["喜び"],
    "否定的": NEGATIVE_EMOTIONS,
    "恐怖・驚き": ["恐怖", "驚き"],
    "なし": [dp.NEUTRAL_LABEL],
}
FPS_GROUP_SUMMARY = "data/fps/insights/fps_group_summary.csv"
VALIDATION_SUMMARY = "data/validation/validation_summary.csv"
VALIDATION_KEY = "data/validation/sample_key.csv"
VALIDATION_LABELS = "validation/labels_claude.csv"
CHUNK_BINS = [0, 1, 2, 4, 8, 10_000]
CHUNK_LABELS = ["1", "2", "3–4", "5–8", "9+"]


def read_insight(name):
    return pd.read_csv(os.path.join(INSIGHTS_DIR, name), encoding="utf-8-sig")


def save(df, name, collected):
    path = os.path.join(OUTPUT_DIR, f"{name}.csv")
    df.to_csv(path, index=False, encoding="utf-8")
    collected[name] = df.to_csv(index=False)
    print(f"保存: {path} ({len(df)}行)")


def build_standalone_page(collected):
    # clone してブラウザで直接開けるよう、d3 と集計CSVをページに埋め込み1ファイルにする
    # (file:// では別ファイルを fetch できず、環境によっては相対パスのスクリプトも読めないため)
    with open(PAGE_SHELL, encoding="utf-8") as f:
        shell = f.read()
    with open(DASHBOARD_BODY, encoding="utf-8") as f:
        body = f.read()
    with open(D3_SCRIPT, encoding="utf-8") as f:
        d3_script = f.read()
    data = json.dumps(collected, ensure_ascii=False, indent=1).replace("</", "<\\/")
    page = (
        shell.replace("/*D3*/", d3_script)
        .replace("/*DATA*/", data)
        .replace("<!--BODY-->", body)
    )
    with open(STANDALONE_PAGE, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print(f"保存: {STANDALONE_PAGE}")


def valence_primary():
    # 感情モデルは否定的な3感情の区別が苦手なため、1位の感情を肯定・否定の単位にまとめる
    p = read_insight("recommend_primary_dist.csv").set_index("recommend_clean")
    rows = []
    for group in ["Recommended", "Not Recommended"]:
        for category, members in VALENCE_GROUPS.items():
            rows.append(
                {
                    "group": group,
                    "category": category,
                    "pct": round(p.loc[group, members].sum(), 2),
                    "detail": " / ".join(
                        f"{e} {p.loc[group, e]:.1f}%" for e in members
                    ),
                }
            )
    return pd.DataFrame(rows)


def negative_ratio(emotions_df):
    return emotions_df[[f"ratio_{e}_pct" for e in NEGATIVE_EMOTIONS]].sum(
        axis=1, min_count=len(NEGATIVE_EMOTIONS)
    )


def valence_playtime(emotions_df):
    df = emotions_df.assign(
        playtime=pd.to_numeric(emotions_df["playtime"], errors="coerce"),
        negative=negative_ratio(emotions_df),
    )
    df = df[df["playtime"] >= 0]
    recommend = df["recommend"].astype(str).str.strip()
    subsets = {
        "all": df,
        "rec": df[recommend == "Recommended"],
        "notrec": df[recommend == "Not Recommended"],
    }
    measures = {"喜び": "ratio_喜び_pct", "否定的": "negative"}
    rows = []
    for subset, frame in subsets.items():
        for measure, column in measures.items():
            rho, low, high, _, n = stats_utils.spearman_with_ci(
                frame["playtime"], frame[column]
            )
            rows.append(
                {
                    "subset": subset,
                    "measure": measure,
                    "n": n,
                    "rho": round(rho, 4),
                    "lo": round(low, 4),
                    "hi": round(high, 4),
                }
            )
    return pd.DataFrame(rows)


def genre_negative(emotions_df):
    overall = round(negative_ratio(emotions_df).mean(), 2)
    g = read_insight("genre_emotion_stats.csv")
    g = g[g["感情"].isin(NEGATIVE_EMOTIONS)]
    s = read_insight("genre_emotion_summary.csv").set_index("parsed_genres")
    sums = g.groupby("ジャンル", sort=False)[
        ["平均割合(%)", "推薦率調整済み平均(%)"]
    ].sum()
    return pd.DataFrame(
        {
            "group": sums.index,
            "reviews": sums.index.map(s["件数"]),
            "titles": g.groupby("ジャンル", sort=False)["タイトル数"]
            .first()
            .to_numpy(),
            "rec_rate": sums.index.map(s["Recommended割合(%)"]),
            "raw": sums["平均割合(%)"].round(2).to_numpy(),
            "adjusted": sums["推薦率調整済み平均(%)"].round(2).to_numpy(),
            "overall": overall,
        }
    )


def fps_negative():
    s = pd.read_csv(FPS_GROUP_SUMMARY, encoding="utf-8-sig")
    raw = s[[f"{e}(%)" for e in NEGATIVE_EMOTIONS]].sum(axis=1)
    adjusted = s[[f"{e}_推薦率調整後(%)" for e in NEGATIVE_EMOTIONS]].sum(axis=1)
    overall = raw[s["グループ"] == "全体"].iloc[0]
    return pd.DataFrame(
        {
            "group": s["グループ"],
            "reviews": s["レビュー件数"],
            "titles": s["タイトル数"],
            "rec_rate": s["Recommended割合(%)"],
            "raw": raw.round(2),
            "adjusted": adjusted.round(2),
            "overall": round(overall, 2),
        }
    )


def adjectives():
    # 頻出上位に加え、評価が逆になる否定の形 (「面白くない」など) も載せる
    a = read_insight("frequent_adjectives.csv")
    negated = a["adj_word"].str.endswith("くない")
    a = a[
        (a.index < TOP_ADJECTIVES) | (negated & (a["adj_count"] >= MIN_NEGATED_REVIEWS))
    ]
    return pd.DataFrame(
        {
            "word": a["adj_word"],
            "negated": negated[a.index].astype(int),
            "reviews": a["adj_count"],
            "rec_pct": a["rec_coverage_pct"],
            "notrec_pct": a["not_rec_coverage_pct"],
            "odds_ratio": a["odds_ratio_rec_vs_not"],
        }
    )


def validation_agreement():
    v = pd.read_csv(VALIDATION_SUMMARY, encoding="utf-8-sig")
    v = v[v["比較"].str.startswith("モデル × ")]
    subset_key = {"Recommended": "rec", "Not Recommended": "notrec"}
    return pd.DataFrame(
        {
            "rater": v["比較"].str.replace("モデル × ", "", regex=False),
            "unit": v["区分"].map(
                {"7区分": "7 区分", "否定的な3感情をまとめる": "肯定・否定"}
            ),
            "subset": v["対象"].map(lambda s: subset_key.get(s, "all")),
            "n": v["件数"],
            "accuracy": v["一致率(%)"],
            "kappa": v["κ係数"],
        }
    )


def validation_distribution():
    # Not Recommended で、人手の判定とモデルの1位の感情がどう分かれるか
    key = pd.read_csv(VALIDATION_KEY, encoding="utf-8-sig").set_index("sample_id")
    labels = pd.read_csv(VALIDATION_LABELS, encoding="utf-8-sig").set_index("sample_id")
    notrec = key[key["recommend"].str.strip() == "Not Recommended"].index
    order = MAIN_EMOTIONS + [dp.NEUTRAL_LABEL]
    return pd.DataFrame(
        {
            "label": order,
            "model": key.loc[notrec, "primary_emotion"]
            .value_counts()
            .reindex(order, fill_value=0)
            .to_numpy(),
            "human": labels.loc[notrec, "label"]
            .value_counts()
            .reindex(order, fill_value=0)
            .to_numpy(),
        }
    )


def length_sensitivity(emotions_df):
    # 512トークン一括入力の旧版と、128トークン区切りの現行版で1位の感情を比べる
    old = pd.read_csv(MAXLEN512_CSV, dtype={"appid": str})
    old = dp.add_emotion_summary_columns(old, MAIN_EMOTIONS)
    score_cols = [f"score_{e}" for e in MAIN_EMOTIONS]
    bins = pd.cut(emotions_df["n_chunks"], CHUNK_BINS, labels=CHUNK_LABELS)
    agree = emotions_df["primary_emotion"] == old["primary_emotion"]
    return pd.DataFrame(
        {
            "n": emotions_df.groupby(bins, observed=True).size(),
            "agree_pct": agree.groupby(bins, observed=True).mean().mul(100).round(1),
            "max_512": old[score_cols]
            .max(axis=1)
            .groupby(bins, observed=True)
            .mean()
            .round(3),
            "max_chunked": emotions_df[score_cols]
            .max(axis=1)
            .groupby(bins, observed=True)
            .mean()
            .round(3),
        }
    ).reset_index(names="chunks")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    emotions_df = pd.read_csv(EMOTIONS_CSV, dtype={"appid": str})
    collected = {}

    save(valence_primary(), "valence_primary", collected)
    save(valence_playtime(emotions_df), "valence_playtime", collected)
    save(genre_negative(emotions_df), "genre_negative", collected)
    save(adjectives(), "adjectives", collected)

    if os.path.exists(FPS_GROUP_SUMMARY):
        save(fps_negative(), "fps_negative", collected)
    else:
        print(f"{FPS_GROUP_SUMMARY} がないため、FPS の比較はスキップ")

    if os.path.exists(VALIDATION_SUMMARY) and os.path.exists(VALIDATION_KEY):
        save(validation_agreement(), "validation_agreement", collected)
        save(validation_distribution(), "validation_distribution", collected)
    else:
        print("妥当性確認の結果がないため、スキップ (14・15 を先に実行)")

    if os.path.exists(MAXLEN512_CSV):
        save(length_sensitivity(emotions_df), "length_sensitivity", collected)
    else:
        print(f"{MAXLEN512_CSV} がないため、入力長の感度分析はスキップ")

    build_standalone_page(collected)


if __name__ == "__main__":
    main()
