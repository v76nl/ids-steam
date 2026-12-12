import hashlib
import importlib
import os

import MeCab
import pandas as pd
import unidic_lite
from tqdm import tqdm

fps_analysis = importlib.import_module("12_analyze_fps_reviews")

ALL_EMOTIONS_CSV = "data/japanese_steam_reviews_emotions.csv"
FPS_APPIDS_CSV = "data/fps/fps_appids.csv"
OUTPUT_DIR = "data/topics"
REVIEWS_PARQUET = os.path.join(OUTPUT_DIR, "reviews.parquet")
TOKENS_PARQUET = os.path.join(OUTPUT_DIR, "tokens.parquet")
TARGET_GROUPS = ["FPS", "FPS以外のAction"]
REVIEW_NO_PREFIX = {"FPS": "F", "FPS以外のAction": "A"}
REVIEW_COLUMNS = [
    "review_id",
    "review_no",
    "group",
    "appid",
    "game_title",
    "is_free_to_play",
    "recommend",
    "playtime",
    "early_access_review",
    "post_date",
    "helpfulness",
    "review",
]


def make_review_id(df):
    # 元データにレビューIDがなく、(appid, user, post_date) でも重複があるため、
    # 本文まで含めたハッシュを作る。同じ入力からは常に同じIDになる
    parts = [
        df[c].fillna("").astype(str) for c in ["appid", "user", "post_date", "review"]
    ]
    key = parts[0] + "\t" + parts[1] + "\t" + parts[2] + "\t" + parts[3]
    return key.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()[:16])


def make_review_no(df):
    # 会話や資料で呼びやすい番号 (F00001 など)。行の順ではなく
    # appid・投稿日・review_id の順に振るので、データを作り直しても変わらない
    order = df.assign(
        _appid=pd.to_numeric(df["appid"]),
        _date=pd.to_datetime(df["post_date"], format="%B %d, %Y", errors="coerce"),
    ).sort_values(["_appid", "_date", "review_id"], na_position="last")
    review_no = pd.Series(index=df.index, dtype=str)
    for name, g in order.groupby("group", sort=False):
        width = len(str(len(g)))
        numbers = range(1, len(g) + 1)
        review_no[g.index] = [f"{REVIEW_NO_PREFIX[name]}{n:0{width}d}" for n in numbers]
    return review_no


def load_reviews():
    all_df = pd.read_csv(ALL_EMOTIONS_CSV, dtype={"appid": str})
    all_df["recommend"] = all_df["recommend"].astype(str).str.strip()
    all_df["playtime"] = pd.to_numeric(all_df["playtime"], errors="coerce")
    fps_appids = set(pd.read_csv(FPS_APPIDS_CSV, dtype={"appid": str})["appid"])
    groups = fps_analysis.build_groups(all_df, fps_appids)

    frames = []
    for name in TARGET_GROUPS:
        g = groups[name].copy()
        g["group"] = name
        g["is_free_to_play"] = fps_analysis.has_genre(g["genres"], "Free To Play")
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)
    df["review_id"] = make_review_id(df)

    before = len(df)
    df = df.drop_duplicates("review_id").reset_index(drop=True)
    print(f"完全に同じレビューを {before - len(df)} 件まとめた")
    df["review_no"] = make_review_no(df)
    return df[REVIEW_COLUMNS]


def tokenize(df):
    tagger = MeCab.Tagger(f"-d {unidic_lite.DICDIR}")
    records = []
    for review_id, text in tqdm(
        zip(df["review_id"], df["review"], strict=True), total=len(df)
    ):
        if not isinstance(text, str):
            continue
        node = tagger.parseToNode(text)
        position = 0
        while node:
            if node.surface:
                f = node.feature.split(",")
                records.append(
                    (
                        review_id,
                        position,
                        node.surface,
                        f[0],
                        f[1] if len(f) > 1 else "",
                        f[7] if len(f) > 7 and f[7] != "*" else "",
                    )
                )
                position += 1
            node = node.next
    tokens = pd.DataFrame(
        records,
        columns=["review_id", "position", "surface", "pos1", "pos2", "lemma"],
    )
    for col in ["pos1", "pos2"]:
        tokens[col] = tokens[col].astype("category")
    return tokens


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    reviews = load_reviews()
    print(reviews.groupby("group").size().to_string())
    reviews.to_parquet(REVIEWS_PARQUET, index=False)
    print(f"保存: {REVIEWS_PARQUET} ({len(reviews)}件)")

    tokens = tokenize(reviews)
    tokens.to_parquet(TOKENS_PARQUET, index=False)
    print(f"保存: {TOKENS_PARQUET} ({len(tokens)}トークン)")


if __name__ == "__main__":
    main()
