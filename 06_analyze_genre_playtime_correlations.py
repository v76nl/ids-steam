import ast
import os
import re

import pandas as pd

import stats_utils

MAIN_EMOTIONS = ["喜び", "悲しみ", "怒り", "恐怖", "驚き", "嫌悪"]
EMOTION_RATIO_COLS = [f"ratio_{e}_pct" for e in MAIN_EMOTIONS]


def parse_genres(genre_str):
    if not isinstance(genre_str, str) or not genre_str.strip():
        return []
    try:
        parsed = ast.literal_eval(genre_str)
        if isinstance(parsed, list):
            return [str(g).strip() for g in parsed if g]
    except Exception:
        pass
    cleaned = re.sub(r"[\[\]'\"]", "", genre_str)
    return [g.strip() for g in cleaned.split(",") if g.strip()]


def analyze_genre_playtime_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """
    ジャンル別のプレイ時間 (playtime) と 6感情の相関分析
    """
    print("\n" + "=" * 80)
    print("【分析4: ジャンル別 プレイ時間 (playtime) と 6感情の相関分析】")
    print("=" * 80)

    df_clean = df.dropna(subset=["genres", "playtime"]).copy()
    df_clean["playtime"] = pd.to_numeric(df_clean["playtime"], errors="coerce")
    df_clean = df_clean.dropna(subset=["playtime"])
    df_clean = df_clean[df_clean["playtime"] >= 0]

    df_clean["parsed_genres"] = df_clean["genres"].apply(parse_genres)
    df_exploded = df_clean.explode("parsed_genres").reset_index(drop=True)
    df_exploded = df_exploded[df_exploded["parsed_genres"].str.len() > 0]

    genre_counts = df_exploded["parsed_genres"].value_counts()
    top_genres = genre_counts.head(12).index.tolist()

    records = []
    for genre in top_genres:
        genre_df = df_exploded[df_exploded["parsed_genres"] == genre]
        # プレイ時間の短いレビューほど Not Recommended が多く、推薦の有無を介した
        # 見かけの相関が混ざるため、Recommended / Not Recommended 別にも求める
        subsets = {
            "全体": genre_df,
            "Recommended": genre_df[genre_df["recommend"] == "Recommended"],
            "Not Recommended": genre_df[genre_df["recommend"] == "Not Recommended"],
        }
        for subset, subset_df in subsets.items():
            record = {
                "ジャンル": genre,
                "対象": subset,
                "件数": len(subset_df),
                "平均時間(h)": round(subset_df["playtime"].mean(), 1),
                "中央値時間(h)": round(subset_df["playtime"].median(), 1),
            }

            # 6感情それぞれの順位相関 (Spearman) と95%信頼区間
            for emotion in MAIN_EMOTIONS:
                rho, low, high, p_value, _ = stats_utils.spearman_with_ci(
                    subset_df["playtime"], subset_df[f"ratio_{emotion}_pct"]
                )
                records.append(
                    {
                        **record,
                        "感情": emotion,
                        "順位相関 (Spearman)": round(rho, 4),
                        "95%CI下限": round(low, 4),
                        "95%CI上限": round(high, 4),
                        "p値": p_value,
                    }
                )

    corr_df = pd.DataFrame(records).set_index(["ジャンル", "対象", "感情"])
    # ジャンル×推薦の有無×感情の多数の検定を同時に行うため Holm 法で補正する
    corr_df["p値 (Holm補正)"] = stats_utils.holm_adjust(corr_df["p値"])

    print("\n--- 主要ジャンル別 プレイ時間 vs 6感情順位相関 (Spearman) ---")
    print(corr_df.to_string())

    return corr_df


def main():
    input_csv = "data/japanese_steam_reviews_emotions.csv"
    output_dir = "data/insights"
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_csv):
        print(f"エラー: データファイル '{input_csv}' が見つかりません。")
        return

    print(f"データファイル '{input_csv}' を読み込んでいます……")
    df = pd.read_csv(input_csv)
    print(f"読込完了: 全 {len(df):,} 件")

    corr_df = analyze_genre_playtime_correlations(df)
    corr_df.to_csv(
        os.path.join(output_dir, "genre_playtime_correlations.csv"),
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 80)
    print(
        f"ジャンル別プレイ時間相関分析完了！結果を '{output_dir}/genre_playtime_correlations.csv' へ出力しました。"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
