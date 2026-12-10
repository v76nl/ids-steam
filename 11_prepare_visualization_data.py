import json
import os

import pandas as pd

import data_processor as dp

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


def recommend_emotions():
    t = read_insight("recommend_emotion_tests.csv")
    return pd.DataFrame(
        {
            "emotion": t["感情"],
            "rec_mean": t["Rec平均"],
            "rec_lo": t["Rec_95%CI下限"],
            "rec_hi": t["Rec_95%CI上限"],
            "notrec_mean": t["NotRec平均"],
            "notrec_lo": t["NotRec_95%CI下限"],
            "notrec_hi": t["NotRec_95%CI上限"],
            "effect_r": t["効果量r (Rec−NotRec)"],
        }
    )


def primary_emotion():
    p = read_insight("recommend_primary_dist.csv").set_index("recommend_clean")
    rows = [
        {
            "emotion": e,
            "rec_pct": p.loc["Recommended", e],
            "notrec_pct": p.loc["Not Recommended", e],
        }
        for e in MAIN_EMOTIONS + [dp.NEUTRAL_LABEL]
    ]
    return pd.DataFrame(rows)


def playtime_corr():
    c = read_insight("playtime_correlations.csv")
    subset_key = {"全体": "all", "Recommended": "rec", "Not Recommended": "notrec"}
    return pd.DataFrame(
        {
            "subset": c["対象"].map(subset_key),
            "emotion": c["感情"],
            "n": c["件数"],
            "rho": c["順位相関 (Spearman)"],
            "lo": c["95%CI下限"],
            "hi": c["95%CI上限"],
            "p_holm": c["p値 (Holm補正)"].map(lambda v: float(f"{v:.3g}")),
        }
    )


def genre_emotions(emotions_df):
    overall = {e: round(emotions_df[f"ratio_{e}_pct"].mean(), 2) for e in MAIN_EMOTIONS}
    g = read_insight("genre_emotion_stats.csv")
    s = read_insight("genre_emotion_summary.csv").set_index("parsed_genres")
    return pd.DataFrame(
        {
            "genre": g["ジャンル"],
            "emotion": g["感情"],
            "reviews": g["ジャンル"].map(s["件数"]),
            "titles": g["タイトル数"],
            "rec_rate": g["ジャンル"].map(s["Recommended割合(%)"]),
            "mean": g["平均割合(%)"],
            "lo": g["95%CI下限"],
            "hi": g["95%CI上限"],
            "adjusted": g["推薦率調整済み平均(%)"],
            "overall": g["感情"].map(overall),
        }
    )


def adjectives():
    a = read_insight("frequent_adjectives.csv").head(TOP_ADJECTIVES)
    return pd.DataFrame(
        {
            "word": a["adj_word"],
            "reviews": a["adj_count"],
            "rec_pct": a["rec_coverage_pct"],
            "notrec_pct": a["not_rec_coverage_pct"],
            "odds_ratio": a["odds_ratio_rec_vs_not"],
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

    save(recommend_emotions(), "recommend_emotions", collected)
    save(primary_emotion(), "primary_emotion", collected)
    save(playtime_corr(), "playtime_corr", collected)
    save(genre_emotions(emotions_df), "genre_emotions", collected)
    save(adjectives(), "adjectives", collected)

    if os.path.exists(MAXLEN512_CSV):
        save(length_sensitivity(emotions_df), "length_sensitivity", collected)
    else:
        print(f"{MAXLEN512_CSV} がないため、入力長の感度分析はスキップ")

    build_standalone_page(collected)


if __name__ == "__main__":
    main()
