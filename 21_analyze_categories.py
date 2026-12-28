"""区間ごとの判定をレビュー単位にまとめ、推薦とプレイ時間との結び付きを調べる。

使い方: 21_analyze_categories.py <labels.jsonl> <区間の CSV> <出力フォルダ> [--shuffle]
--shuffle は動作確認用。判定をレビューの間で入れ替え、本当の結果が見えないようにする
"""

import importlib
import json
import os
import sys

import numpy as np
import pandas as pd

import stats_utils

playtime = importlib.import_module("20_analyze_fps_playtime")
keyness = playtime.keyness

NAMES = {
    1: "不具合・最適化",
    2: "サーバー・マッチング",
    3: "銃撃戦・操作性",
    4: "敵AI・難易度・バランス",
    5: "モード・進行",
    6: "価格・課金",
    7: "運営対応",
    8: "UI・日本語化",
    9: "映像・音声・マップ",
    10: "他プレイヤー・チート",
    11: "緊張感・爽快感",
    12: "その他",
    13: "単純評価",
    14: "ゴミ箱",
    16: "ストーリー",
}
EXCLUDE = 14


def load_labels(labels_path, segments_path, shuffle=False):
    ids = pd.read_csv(segments_path, encoding="utf-8-sig", dtype=str)
    ids = ids.drop_duplicates("レビューID").set_index("レビューID")["照合用ID"]
    with open(labels_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    names = [r["id"] for r in records]
    if len(set(names)) != len(names):
        raise ValueError("同じレビューの判定が 2 回入っている")
    if shuffle:
        names = list(np.random.default_rng(0).permutation(names))
    rows = []
    for name, record in zip(names, records):
        for no, labels in record["labels"]:
            for label in labels:
                category, polarity, *request = label.split(":")
                rows.append((ids[name], no, int(category), polarity, bool(request)))
    columns = ["review_id", "no", "category", "polarity", "request"]
    done = ids[[r["id"] for r in records]]
    return pd.DataFrame(rows, columns=columns), done


def review_flags(labels, review_ids):
    use = labels[labels["polarity"].isin(["肯定", "否定"])]
    use = use[use["category"] != EXCLUDE]
    key = use["category"].map(NAMES) + "/" + use["polarity"]
    table = pd.crosstab(use["review_id"], key).clip(upper=1)
    columns = [
        f"{n}/{p}" for c, n in NAMES.items() if c != EXCLUDE for p in ("肯定", "否定")
    ]
    return table.reindex(index=review_ids, columns=columns, fill_value=0)


def overview(labels, reviews):
    total = len(reviews)
    title = reviews.set_index("review_id")["appid"]
    size = title.value_counts()
    rows = []
    for category, name in NAMES.items():
        part = labels[labels["category"] == category]
        mentioned = pd.Index(part["review_id"].unique())
        by_title = title.loc[mentioned].value_counts().reindex(size.index, fill_value=0)
        share = part["polarity"].value_counts(normalize=True) * 100
        rows.append(
            {
                "番号": category,
                "カテゴリ": name,
                "区間": part[["review_id", "no"]].drop_duplicates().shape[0],
                "触れたレビュー": len(mentioned),
                "触れたレビュー(%)": len(mentioned) / total * 100,
                "タイトル均等(%)": (by_title / size).mean() * 100,
                "肯定(%)": share.get("肯定", 0),
                "否定(%)": share.get("否定", 0),
                "中立(%)": share.get("中立", 0),
                "要望(件)": int(part["request"].sum()),
            }
        )
    return pd.DataFrame(rows).round(1)


def compare(df, side, labels):
    flags = review_flags(labels, df["review_id"])
    out = playtime.stratified_odds_ratios(
        flags, side.to_numpy(), df["stratum"].to_numpy(), df["appid"].to_numpy()
    )
    out["p値 (Holm補正)"] = stats_utils.holm_adjust(out["p値"].fillna(1))
    return out


def by_length(df):
    order = df.groupby("appid")["chars"].rank(method="first", pct=True)
    bins = np.ceil(order * playtime.LENGTH_BINS).astype(int).astype(str)
    return df["appid"].astype(str) + "/" + bins


def merge(main, others):
    out = main.copy()
    for name, table in others.items():
        out[f"オッズ比 ({name})"] = table["オッズ比"]
    signs = np.sign(out.filter(like="オッズ比 (") - 1)
    out["ほかの設定でも同じ向き"] = signs.eq(np.sign(out["オッズ比"] - 1), axis=0).all(
        axis=1
    )
    return out.sort_values("p値").round(4).rename_axis("カテゴリ/肯否")


def title_table(labels, reviews):
    use = playtime.select_titles(reviews)
    flags = review_flags(labels, use["review_id"])
    table = flags.groupby(use["appid"].to_numpy()).mean() * 100
    names = use.groupby("appid")["game_title"].first()
    table.insert(0, "レビュー件数", use.groupby("appid").size())
    table.insert(0, "タイトル", names)
    return table.sort_values("レビュー件数", ascending=False).round(1)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    labels_path, segments_path, output = args
    labels, done = load_labels(labels_path, segments_path, "--shuffle" in sys.argv)

    reviews = pd.read_parquet(keyness.REVIEWS_PARQUET)
    fps = reviews[reviews["group"] == keyness.FPS].copy()
    print(
        "FPS",
        len(fps),
        "判定済み",
        len(done),
        "照合できない",
        (~done.isin(fps["review_id"])).sum(),
    )
    fps = fps[fps["review_id"].isin(done)]
    fps["is_early_access"] = fps["early_access_review"].notna()
    fps["chars"] = fps["review"].str.len()
    fps["date_number"] = pd.to_datetime(fps["post_date"], errors="coerce").map(
        lambda x: x.toordinal() if pd.notna(x) else np.nan
    )

    negative = fps["recommend"] != playtime.REC
    plain = compare(fps.assign(stratum=fps["appid"].astype(str)), negative, labels)
    matched = compare(fps.assign(stratum=by_length(fps)), negative, labels)
    recommend = merge(matched, {"文字数をそろえない": plain}).rename(
        columns={
            "上位での割合(%)": "非推薦での割合(%)",
            "残りでの割合(%)": "推薦での割合(%)",
        }
    )

    settings = playtime.variants(fps)
    tables = {}
    for name in ("主な設定", "上位10%", "上位30%", "推薦のみ", "非推薦のみ"):
        df = settings[name]
        # 主な設定だけは文字数をそろえない場合も残す
        if name == "主な設定":
            tables["文字数をそろえない"] = compare(df, df["top"], labels)
        tables[name] = compare(df.assign(stratum=by_length(df)), df["top"], labels)
    top20 = merge(tables.pop("主な設定"), tables)

    os.makedirs(output, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for name, table, index in [
        ("category_overview", overview(labels, fps), False),
        ("category_recommend", recommend, True),
        ("category_top20", top20, True),
        ("category_by_title", title_table(labels, fps), False),
    ]:
        table.to_csv(
            os.path.join(output, f"{name}.csv"), index=index, encoding="utf-8-sig"
        )
        print(f"\n{name}\n{table.head(30).to_string()}")


if __name__ == "__main__":
    main()
