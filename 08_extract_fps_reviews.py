import argparse
import json
import os

import pandas as pd

GAMES_JSON = "data/games.json"
INPUT_FILES = {
    "data/japanese_steam_reviews.csv": "japanese_fps_reviews.csv",
    "data/japanese_steam_reviews_emotions.csv": "japanese_fps_reviews_emotions.csv",
}
OUTPUT_DIR = "data/fps"


def select_fps_games(json_path, max_rank, required_genre):
    # FPSタグが上位max_rank位以内、かつ指定ジャンルを持つタイトルを抽出
    with open(json_path, "r", encoding="utf-8") as file_obj:
        games = json.load(file_obj)

    rows = []
    for app_id, item in games.items():
        tags = item.get("tags")
        if not isinstance(tags, dict):
            continue

        # tagsは票数の多い順に並んでいる
        tag_names = list(tags.keys())
        if "FPS" not in tag_names[:max_rank]:
            continue

        genres = item.get("genres", [])
        if required_genre and required_genre not in genres:
            continue

        rows.append(
            {
                "appid": str(app_id),
                "game_title": item.get("name", "Unknown"),
                "fps_tag_rank": tag_names.index("FPS") + 1,
                "genres": ", ".join(genres),
                "top_tags": ", ".join(tag_names[:5]),
            }
        )
    return pd.DataFrame(rows)


def filter_reviews(input_csv, output_csv, fps_appids):
    # レビューCSVをFPSタイトルのAppIDで絞り込んで保存
    reviews_df = pd.read_csv(input_csv, dtype={"appid": str}, encoding="utf-8-sig")
    fps_reviews_df = reviews_df[reviews_df["appid"].isin(fps_appids)]
    fps_reviews_df.to_csv(output_csv, index=False, encoding="utf-8")
    return fps_reviews_df


def main():
    parser = argparse.ArgumentParser(
        description="日本語レビューからFPSタイトルのレビューを抽出する"
    )
    parser.add_argument(
        "--max-rank",
        type=int,
        default=5,
        help="FPSタグの票数順位の上限 (既定: 5)",
    )
    parser.add_argument(
        "--genre",
        default="Action",
        help="必須とするジャンル。空文字で無効化 (既定: Action)",
    )
    args = parser.parse_args()

    if not os.path.exists(GAMES_JSON):
        print("エラー: data/games.json がありません。先に 01 を実行してください。")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(
        f"条件: FPSタグが{args.max_rank}位以内"
        + (f" かつ genres に {args.genre}" if args.genre else "")
    )
    fps_games_df = select_fps_games(GAMES_JSON, args.max_rank, args.genre)
    fps_appids = set(fps_games_df["appid"])
    print(f"条件に合うタイトル: {len(fps_appids)}件 (games.json全体)")

    review_counts = None
    for input_csv, output_name in INPUT_FILES.items():
        if not os.path.exists(input_csv):
            print(f"スキップ: {input_csv} がありません。")
            continue

        output_csv = os.path.join(OUTPUT_DIR, output_name)
        fps_reviews_df = filter_reviews(input_csv, output_csv, fps_appids)
        print(
            f"{input_csv} -> {output_csv}: {len(fps_reviews_df)}件"
            f" ({fps_reviews_df['appid'].nunique()}タイトル)"
        )
        if review_counts is None:
            review_counts = fps_reviews_df["appid"].value_counts()

    # タイトル一覧に日本語レビュー件数を付けて保存
    if review_counts is not None:
        fps_games_df["jp_reviews"] = (
            fps_games_df["appid"].map(review_counts).fillna(0).astype(int)
        )
        fps_games_df = fps_games_df.sort_values("jp_reviews", ascending=False)
    appids_csv = os.path.join(OUTPUT_DIR, "fps_appids.csv")
    fps_games_df.to_csv(appids_csv, index=False, encoding="utf-8")
    print(f"タイトル一覧: {appids_csv}")


if __name__ == "__main__":
    main()
