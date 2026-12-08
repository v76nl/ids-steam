import os

import numpy as np
import pandas as pd

import data_processor

MAIN_EMOTIONS = ["喜び", "悲しみ", "怒り", "恐怖", "驚き", "嫌悪"]
EMOTIONS_CSV = "data/japanese_steam_reviews_emotions.csv"
BACKUP_CSV = "data/japanese_steam_reviews_emotions_sigmoid.csv"


def main():
    # 旧版03は回帰モデルの出力にsigmoidをかけて保存していた。
    # sigmoidは単調で逆関数 (logit) を持つため、再推論せずに回帰値へ戻せる。
    # 元ファイルは BACKUP_CSV に退避する。移行済みなら何もしない
    # (再変換すると、移行後に10で行った言語判定の除外などが元に戻ってしまうため)。
    if os.path.exists(BACKUP_CSV) and os.path.exists(EMOTIONS_CSV):
        print(f"移行済みです ('{BACKUP_CSV}' が存在します)。処理を終了します。")
        return
    if not os.path.exists(BACKUP_CSV):
        if not os.path.exists(EMOTIONS_CSV):
            print(f"エラー: '{EMOTIONS_CSV}' がありません。")
            return
        os.rename(EMOTIONS_CSV, BACKUP_CSV)
        print(f"元ファイルを '{BACKUP_CSV}' に退避しました。")

    df = pd.read_csv(BACKUP_CSV, encoding="utf-8-sig")
    print(f"読込完了: {len(df):,} 件")

    for emotion in MAIN_EMOTIONS:
        col = f"score_{emotion}"
        # 保存値は小数4桁に丸められているため、0と1ちょうどは避けて変換する
        prob = df[col].clip(1e-4, 1 - 1e-4)
        df[col] = np.log(prob / (1 - prob)).round(4)

    df = data_processor.add_emotion_summary_columns(df, MAIN_EMOTIONS)

    no_emotion = df[f"ratio_{MAIN_EMOTIONS[0]}_pct"].isna().sum()
    print(f"全感情の回帰値が0以下 (構成比を定義できない) レビュー: {no_emotion:,} 件")

    df.to_csv(EMOTIONS_CSV, index=False, encoding="utf-8-sig")
    print(f"回帰値に戻したファイルを '{EMOTIONS_CSV}' に保存しました。")


if __name__ == "__main__":
    main()
