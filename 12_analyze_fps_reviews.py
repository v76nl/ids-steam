import importlib
import os
from collections import Counter

import MeCab
import pandas as pd
import unidic_lite
from tqdm import tqdm

import data_processor as dp
import stats_utils

frequent_words = importlib.import_module("07_analyze_frequent_words")

MAIN_EMOTIONS = ["喜び", "悲しみ", "怒り", "恐怖", "驚き", "嫌悪"]
EMOTION_RATIO_COLS = [f"ratio_{e}_pct" for e in MAIN_EMOTIONS]
ALL_EMOTIONS_CSV = "data/japanese_steam_reviews_emotions.csv"
FPS_EMOTIONS_CSV = "data/fps/japanese_fps_reviews_emotions.csv"
FPS_APPIDS_CSV = "data/fps/fps_appids.csv"
OUTPUT_DIR = "data/fps/insights"
MIN_TITLE_REVIEWS = 50
REC = "Recommended"
NOT_REC = "Not Recommended"


def has_genre(genres, name):
    return genres.fillna("").str.contains(name, regex=False)


def build_groups(all_df, fps_appids):
    # FPSと、FPSを除いたActionを比べる。FPSは基本無料かどうかでも分ける
    is_fps = all_df["appid"].isin(fps_appids)
    is_action = has_genre(all_df["genres"], "Action")
    is_f2p = has_genre(all_df["genres"], "Free To Play")
    return {
        "全体": all_df,
        "FPS以外のAction": all_df[is_action & ~is_fps],
        "FPS": all_df[is_fps],
        "FPS (基本無料)": all_df[is_fps & is_f2p],
        "FPS (有料)": all_df[is_fps & ~is_f2p],
    }


def group_summary(groups, overall_rec_rate):
    records = []
    for name, df in groups.items():
        is_rec = df["recommend"] == REC
        row = {
            "グループ": name,
            "レビュー件数": len(df),
            "タイトル数": df["appid"].nunique(),
            "Recommended割合(%)": round(is_rec.mean() * 100, 1),
            "プレイ時間中央値(h)": round(df["playtime"].median(), 1),
        }
        for emotion, col in zip(MAIN_EMOTIONS, EMOTION_RATIO_COLS, strict=True):
            mean, low, high = stats_utils.cluster_bootstrap_mean_ci(
                df[col], df["appid"]
            )
            adjusted = (
                overall_rec_rate * df.loc[is_rec, col].mean()
                + (1 - overall_rec_rate) * df.loc[~is_rec, col].mean()
            )
            row[f"{emotion}(%)"] = round(mean, 2)
            row[f"{emotion}_95%CI"] = f"{low:.2f}–{high:.2f}"
            row[f"{emotion}_推薦率調整後(%)"] = round(adjusted, 2)
        records.append(row)
    return pd.DataFrame(records).set_index("グループ")


def fps_vs_action_tests(groups):
    # 推薦の有無で感情は大きく変わるため、Recommended / Not Recommended の中でそれぞれ比べる
    fps = groups["FPS"]
    action = groups["FPS以外のAction"]
    records = []
    for subset in [REC, NOT_REC]:
        a = fps[fps["recommend"] == subset]
        b = action[action["recommend"] == subset]
        for emotion, col in zip(MAIN_EMOTIONS, EMOTION_RATIO_COLS, strict=True):
            r, p = stats_utils.mann_whitney_effect(a[col], b[col])
            records.append(
                {
                    "対象": subset,
                    "感情": emotion,
                    "FPS平均": round(a[col].mean(), 2),
                    "FPS以外のAction平均": round(b[col].mean(), 2),
                    "効果量r (FPS−Action)": round(r, 3),
                    "p値": p,
                }
            )
    result = pd.DataFrame(records)
    result["p値 (Holm補正)"] = stats_utils.holm_adjust(result["p値"])
    return result


def primary_distribution(groups):
    frames = []
    for name in ["FPS以外のAction", "FPS"]:
        df = groups[name]
        dist = (
            pd.crosstab(df["recommend"], df["primary_emotion"], normalize="index") * 100
        )
        dist.index = [f"{name} / {idx}" for idx in dist.index]
        frames.append(dist)
    columns = MAIN_EMOTIONS + [dp.NEUTRAL_LABEL]
    return pd.concat(frames).reindex(columns=columns, fill_value=0).round(2)


def playtime_correlations(fps_df):
    records = []
    subsets = {
        "全体": fps_df,
        REC: fps_df[fps_df["recommend"] == REC],
        NOT_REC: fps_df[fps_df["recommend"] == NOT_REC],
    }
    for subset, df in subsets.items():
        for emotion, col in zip(MAIN_EMOTIONS, EMOTION_RATIO_COLS, strict=True):
            rho, low, high, p, n = stats_utils.spearman_with_ci(df["playtime"], df[col])
            records.append(
                {
                    "対象": subset,
                    "感情": emotion,
                    "件数": n,
                    "順位相関 (Spearman)": round(rho, 4),
                    "95%CI下限": round(low, 4),
                    "95%CI上限": round(high, 4),
                    "p値": p,
                }
            )
    result = pd.DataFrame(records)
    result["p値 (Holm補正)"] = stats_utils.holm_adjust(result["p値"])
    return result


def title_profiles(fps_df):
    # レビューが少ないタイトルは割合が安定しないため、一定件数以上に絞る
    counts = fps_df["appid"].value_counts()
    target = fps_df[fps_df["appid"].isin(counts[counts >= MIN_TITLE_REVIEWS].index)]
    records = []
    for appid, df in target.groupby("appid"):
        is_rec = df["recommend"] == REC
        not_rec = df[~is_rec]
        row = {
            "appid": appid,
            "タイトル": df["game_title"].iloc[0],
            "基本無料": bool(has_genre(df["genres"], "Free To Play").iloc[0]),
            "レビュー件数": len(df),
            "Recommended割合(%)": round(is_rec.mean() * 100, 1),
            "プレイ時間中央値(h)": round(df["playtime"].median(), 1),
        }
        for emotion, col in zip(MAIN_EMOTIONS, EMOTION_RATIO_COLS, strict=True):
            row[f"{emotion}(%)"] = round(df[col].mean(), 2)
        # 不満の中身を比べるため、Not Recommended の中での怒り・嫌悪も出す
        row["NotRec件数"] = len(not_rec)
        row["NotRec内の怒り(%)"] = round(not_rec["ratio_怒り_pct"].mean(), 2)
        row["NotRec内の嫌悪(%)"] = round(not_rec["ratio_嫌悪_pct"].mean(), 2)
        records.append(row)
    return pd.DataFrame(records).sort_values("レビュー件数", ascending=False)


def frequent_words_by_recommend(fps_df):
    tagger = MeCab.Tagger(f"-d {unidic_lite.DICDIR}")
    counters = {
        key: Counter()
        for key in ["noun_all", "noun_rec", "noun_not", "adj_all", "adj_rec", "adj_not"]
    }
    for review, recommend in tqdm(
        zip(fps_df["review"], fps_df["recommend"]), total=len(fps_df)
    ):
        nouns, adjectives = frequent_words.extract_unique_words(review, tagger)
        side = "rec" if recommend == REC else "not"
        counters["noun_all"].update(nouns)
        counters[f"noun_{side}"].update(nouns)
        counters["adj_all"].update(adjectives)
        counters[f"adj_{side}"].update(adjectives)

    n_all = len(fps_df)
    n_rec = int((fps_df["recommend"] == REC).sum())
    n_not = n_all - n_rec
    nouns = frequent_words.get_top_df(
        counters["noun_all"],
        counters["noun_rec"],
        counters["noun_not"],
        n_all,
        n_rec,
        n_not,
        "noun",
    )
    adjectives = frequent_words.get_top_df(
        counters["adj_all"],
        counters["adj_rec"],
        counters["adj_not"],
        n_all,
        n_rec,
        n_not,
        "adj",
    )
    return nouns, adjectives


def save(df, name, index=True):
    path = os.path.join(OUTPUT_DIR, name)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    print(f"保存: {path}")


def main():
    for path in [ALL_EMOTIONS_CSV, FPS_EMOTIONS_CSV, FPS_APPIDS_CSV]:
        if not os.path.exists(path):
            print(f"エラー: '{path}' が見つかりません。")
            return
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_df = pd.read_csv(ALL_EMOTIONS_CSV, dtype={"appid": str})
    fps_df = pd.read_csv(FPS_EMOTIONS_CSV, dtype={"appid": str})
    fps_appids = set(pd.read_csv(FPS_APPIDS_CSV, dtype={"appid": str})["appid"])
    overall_rec_rate = (all_df["recommend"] == REC).mean()
    groups = build_groups(all_df, fps_appids)

    summary = group_summary(groups, overall_rec_rate)
    print("\n--- 1. グループ別の推薦率と感情の構成比 ---")
    print(summary.to_string())
    save(summary, "fps_group_summary.csv")

    tests = fps_vs_action_tests(groups)
    print("\n--- 2. FPS と FPS以外のAction の比較 (推薦の有無別) ---")
    print(tests.to_string(index=False))
    save(tests, "fps_vs_action_tests.csv", index=False)

    primary = primary_distribution(groups)
    print("\n--- 3. 1位の感情の分布 (%) ---")
    print(primary.to_string())
    save(primary, "fps_primary_dist.csv")

    correlations = playtime_correlations(fps_df)
    print("\n--- 4. FPS のプレイ時間と感情の順位相関 ---")
    print(correlations.to_string(index=False))
    save(correlations, "fps_playtime_correlations.csv", index=False)

    titles = title_profiles(fps_df)
    print(
        f"\n--- 5. タイトル別の感情プロファイル (レビュー{MIN_TITLE_REVIEWS}件以上) ---"
    )
    print(titles.to_string(index=False))
    save(titles, "fps_title_profiles.csv", index=False)

    print("\n--- 6. FPS の頻出語 (Recommended / Not Recommended) ---")
    nouns, adjectives = frequent_words_by_recommend(fps_df)
    save(nouns, "fps_frequent_nouns.csv", index=False)
    save(adjectives, "fps_frequent_adjectives.csv", index=False)


if __name__ == "__main__":
    main()
