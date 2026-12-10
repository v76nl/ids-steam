import glob
import itertools
import os

import numpy as np
import pandas as pd

VALIDATION_DIR = "data/validation"
KEY_CSV = os.path.join(VALIDATION_DIR, "sample_key.csv")
# 判定ファイルは data/validation/ (各自の作業用) と validation/ (リポジトリで共有) の両方から探す
LABEL_PATTERNS = [
    os.path.join(VALIDATION_DIR, "labels_*.csv"),
    "validation/labels_*.csv",
]
OUTPUT_CSV = os.path.join(VALIDATION_DIR, "validation_summary.csv")
LABELS = ["喜び", "悲しみ", "怒り", "恐怖", "驚き", "嫌悪", "なし"]
MODEL = "モデル"
# 怒り・嫌悪・悲しみの区別を問わない場合の一致度も出す
MERGED = {"悲しみ": "否定的", "怒り": "否定的", "嫌悪": "否定的"}


def load_labels():
    annotators = {}
    for path in sorted(
        set(itertools.chain.from_iterable(glob.glob(p) for p in LABEL_PATTERNS))
    ):
        name = os.path.basename(path)[len("labels_") : -len(".csv")]
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        labels = df.set_index("sample_id")["label"].str.strip()
        invalid = labels.dropna()[~labels.dropna().isin(LABELS)]
        if not invalid.empty:
            raise ValueError(
                f"{path} に想定外のラベルがあります: {sorted(set(invalid))}"
            )
        labels = labels.dropna()
        if name in annotators:
            print(f"注意: {name} の判定が複数あるため {path} を使う")
        annotators[name] = labels
        print(f"読込: {path} ({len(labels)}件)")
    return annotators


def agreement(a, b, weights=None, labels=LABELS):
    # 一致率と Cohen の κ 係数 (偶然の一致を差し引いた一致度。1で完全一致、0で偶然と同程度)
    common = a.index.intersection(b.index)
    a, b = a[common], b[common]
    w = pd.Series(1.0, index=common) if weights is None else weights[common]
    table = pd.crosstab(
        pd.Categorical(a, categories=labels),
        pd.Categorical(b, categories=labels),
        values=w.to_numpy(),
        aggfunc="sum",
        dropna=False,
    ).fillna(0)
    p = table.to_numpy() / w.sum()
    observed = np.trace(p)
    expected = (p.sum(axis=1) * p.sum(axis=0)).sum()
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return len(common), observed, kappa


def main():
    if not os.path.exists(KEY_CSV):
        print(
            f"エラー: '{KEY_CSV}' がありません。先に 14_sample_emotion_validation.py を実行してください。"
        )
        return
    key = pd.read_csv(KEY_CSV, encoding="utf-8-sig", dtype={"appid": str}).set_index(
        "sample_id"
    )
    annotators = load_labels()
    if not annotators:
        print("判定ファイル (labels_<名前>.csv) が見つかりません。")
        return

    # Recommended と Not Recommended を同数ずつ取っているため、全体の値は実際の比率で重み付けする
    population_rec_rate = 0.756
    sample_rec_rate = (key["recommend"] == "Recommended").mean()
    weights = key["recommend"].map(
        {
            "Recommended": population_rec_rate / sample_rec_rate,
            "Not Recommended": (1 - population_rec_rate) / (1 - sample_rec_rate),
        }
    )

    raters = {MODEL: key["primary_emotion"], **annotators}
    rows = []
    merged_labels = list(dict.fromkeys(MERGED.get(label, label) for label in LABELS))
    for (name_a, a), (name_b, b) in itertools.combinations(raters.items(), 2):
        for unit, la, lb, labels in [
            ("7区分", a, b, LABELS),
            (
                "否定的な3感情をまとめる",
                a.replace(MERGED),
                b.replace(MERGED),
                merged_labels,
            ),
        ]:
            for subset in [
                "全体 (母集団の比率で重み付け)",
                "Recommended",
                "Not Recommended",
            ]:
                if subset.startswith("全体"):
                    n, acc, kappa = agreement(la, lb, weights, labels)
                else:
                    ids = key.index[key["recommend"] == subset]
                    n, acc, kappa = agreement(
                        la[la.index.isin(ids)], lb[lb.index.isin(ids)], labels=labels
                    )
                rows.append(
                    {
                        "比較": f"{name_a} × {name_b}",
                        "区分": unit,
                        "対象": subset,
                        "件数": n,
                        "一致率(%)": round(acc * 100, 1),
                        "κ係数": round(kappa, 3),
                    }
                )
    summary = pd.DataFrame(rows)
    print("\n--- 1. 判定の一致度 ---")
    print(summary.to_string(index=False))
    summary.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    for name, labels in annotators.items():
        common = labels.index.intersection(key.index)
        table = pd.crosstab(
            pd.Categorical(labels[common], categories=LABELS),
            pd.Categorical(key.loc[common, "primary_emotion"], categories=LABELS),
            rownames=[name],
            colnames=[MODEL],
            dropna=False,
        )
        print(f"\n--- 2. {name} とモデルの判定の対応 (行: {name}、列: モデル) ---")
        print(table.to_string())
        table.to_csv(
            os.path.join(VALIDATION_DIR, f"confusion_{name}.csv"), encoding="utf-8-sig"
        )

        print(f"\n--- 3. {name} の判定の分布 (%、推薦の有無別) ---")
        dist = pd.crosstab(
            key.loc[common, "recommend"],
            pd.Categorical(labels[common], categories=LABELS),
            normalize="index",
            dropna=False,
        )
        print((dist * 100).round(1).to_string())


if __name__ == "__main__":
    main()
