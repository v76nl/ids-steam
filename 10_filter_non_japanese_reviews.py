import os

import pandas as pd
from tqdm import tqdm

import data_processor

REVIEWS_CSV = "data/japanese_steam_reviews.csv"
EMOTIONS_CSV = "data/japanese_steam_reviews_emotions.csv"
BACKUP_SUFFIX = "_before_langfilter.csv"


def backup_path(path):
    return path.removesuffix(".csv") + BACKUP_SUFFIX


def main():
    # 旧版02 (かな密度のみで判定) で作った既存CSVに、02と同じ言語判定の条件を後からかける。
    # 3,100万件からの再抽出は不要で、結果は新版02で抽出し直した場合と同じになる。
    # 元ファイルは *_before_langfilter.csv に退避し、2回目以降はバックアップから処理する。
    for path in (REVIEWS_CSV, EMOTIONS_CSV):
        if not os.path.exists(backup_path(path)):
            if not os.path.exists(path):
                print(f"エラー: '{path}' がありません。")
                return
            os.rename(path, backup_path(path))
            print(f"元ファイルを '{backup_path(path)}' に退避しました。")

    reviews_df = pd.read_csv(backup_path(REVIEWS_CSV), dtype={"appid": str})
    emotions_df = pd.read_csv(
        backup_path(EMOTIONS_CSV), dtype={"appid": str}, encoding="utf-8-sig"
    )

    # 感情CSVは03が日本語レビューCSVを行順そのままに処理したものなので、行対応を確認してから同じ条件で絞る
    same_rows = (
        len(reviews_df) == len(emotions_df)
        and (
            reviews_df["review"].astype(str).values
            == emotions_df["review"].astype(str).values
        ).all()
    )
    if not same_rows:
        print("エラー: 日本語レビューCSVと感情CSVの行が対応していません。")
        return

    ja_share = pd.Series(
        [
            data_processor.japanese_share(text)
            for text in tqdm(reviews_df["review"], desc="言語判定")
        ],
        index=reviews_df.index,
    ).round(3)
    keep = ja_share >= data_processor.JAPANESE_SHARE_THRESHOLD
    print(
        f"日本語部分の割合 {data_processor.JAPANESE_SHARE_THRESHOLD} 以上: "
        f"{keep.sum():,} 件を残し、{(~keep).sum():,} 件を除外"
    )

    for df, path, encoding in (
        (reviews_df, REVIEWS_CSV, "utf-8"),
        (emotions_df, EMOTIONS_CSV, "utf-8-sig"),
    ):
        df.insert(df.columns.get_loc("source_file") + 1, "ja_share", ja_share)
        df[keep].to_csv(path, index=False, encoding=encoding)
        print(f"'{path}' を保存しました。")


if __name__ == "__main__":
    main()
