import argparse
import os

import pandas as pd

EMOTIONS_CSV = "data/japanese_steam_reviews_emotions.csv"
OUTPUT_DIR = "data/validation"
SAMPLES_PER_GROUP = 100
SEED = 0
GROUPS = ["Recommended", "Not Recommended"]
KEY_COLUMNS = [
    "appid",
    "game_title",
    "recommend",
    "playtime",
    "n_chunks",
    "primary_emotion",
    "ratio_喜び_pct",
    "ratio_悲しみ_pct",
    "ratio_怒り_pct",
    "ratio_恐怖_pct",
    "ratio_驚き_pct",
    "ratio_嫌悪_pct",
]


def main():
    parser = argparse.ArgumentParser(
        description="感情モデルの判定を人手の判定と比べるためのサンプルと判定用シートを作る"
    )
    parser.add_argument("--per-group", type=int, default=SAMPLES_PER_GROUP)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if not os.path.exists(EMOTIONS_CSV):
        print(f"エラー: '{EMOTIONS_CSV}' が見つかりません。")
        return
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(EMOTIONS_CSV, dtype={"appid": str})
    # Recommended と Not Recommended を同数ずつ取り、少ない側の推定も安定させる
    sample = pd.concat(
        [
            df[df["recommend"] == group].sample(args.per_group, random_state=args.seed)
            for group in GROUPS
        ]
    )
    # 判定する人が推薦の有無を推測できない順に並べ替える
    sample = sample.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    sample.insert(0, "sample_id", [f"S{i + 1:03d}" for i in range(len(sample))])

    # 判定用シートには本文だけを載せ、モデルの結果や推薦の有無は見せない
    sheet = sample[["sample_id", "review"]].assign(label="", memo="")
    sheet_path = os.path.join(OUTPUT_DIR, "annotation_sheet.csv")
    sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")

    key_path = os.path.join(OUTPUT_DIR, "sample_key.csv")
    sample[["sample_id", *KEY_COLUMNS]].to_csv(
        key_path, index=False, encoding="utf-8-sig"
    )

    print(f"判定用シート: {sheet_path} ({len(sheet)}件)")
    print(f"モデルの結果 (判定が終わるまで見ない): {key_path}")


if __name__ == "__main__":
    main()
