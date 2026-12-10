import os
import re

import MeCab
import pandas as pd
import unidic_lite
from tqdm import tqdm

ALL_EMOTIONS_CSV = "data/japanese_steam_reviews_emotions.csv"
FPS_EMOTIONS_CSV = "data/fps/japanese_fps_reviews_emotions.csv"
OUTPUT_DIR = "data/insights"
REC = "Recommended"
NOT_REC = "Not Recommended"
OTHER_LABEL = "その他"
EXAMPLES_PER_USAGE = 5
EXAMPLE_WINDOW = 30
SENTENCE = r"[^。！？!?\n]"

# 頻出語分析で低評価側に偏った語が、本文でどう使われているかを分類する。
# 用法は上から順に判定し、最初に当てはまったものを採る。どれにも当てはまらなければ「その他」
WORD_USAGES = {
    "期待": {
        "dataset": "all",
        "pattern": r"期待(?!値)",
        "usages": [
            (
                "期待はずれ・期待以下",
                (
                    r"期待(外れ|はずれ|ハズレ|以下|を裏切|に(は)?応え(られ)?な|ほど(じゃ|では|で)な|しすぎ|し過ぎ)"
                    r"|期待(して|し)(い)?た(ん(です|だ))?(のに|けど|が|分|だけ)"
                ),
            ),
            (
                "今後への期待",
                (
                    rf"(今後|これから|アプデ|アップデート|続編|改善|修正|次回作|次作|正式|DLC|将来){SENTENCE}{{0,8}}期待"
                    r"|期待(して(い)?ます|してる|したい|しよう|大|を込め|しております)"
                ),
            ),
        ],
    },
    "チーター": {
        "dataset": "fps",
        "pattern": r"チーター",
        "usages": [
            (
                "チーターが多い",
                rf"チーター{SENTENCE}{{0,8}}(多|だらけ|蔓延|ばかり|ばっか|溢れ|あふれ|増え|まみれ|しかい|ばっかり)",
            ),
            (
                "対策・運営への不満",
                rf"チーター{SENTENCE}{{0,12}}(対策|BAN|放置|野放し|運営)|(対策|運営){SENTENCE}{{0,10}}チーター",
            ),
        ],
    },
    "起動": {
        "dataset": "fps",
        "pattern": r"起動",
        "usages": [
            (
                "起動できない・落ちる",
                (
                    r"起動(し|でき|出来)(ない|なく|ず|ませ|なかっ)"
                    rf"|起動{SENTENCE}{{0,10}}(落ち|クラッシュ|エラー|不具合|しな|できな|出来な|フリーズ)"
                ),
            ),
            ("起動が遅い・重い", rf"起動{SENTENCE}{{0,8}}(重|長|遅|時間がかか)"),
        ],
    },
    "金": {
        "dataset": "fps",
        "pattern": r"(?<![課集料賞年資現税代送])金(?![曜属髪色額])",
        "usages": [
            (
                "金の無駄・返金",
                rf"金{SENTENCE}{{0,6}}(無駄|返せ|返して|ドブ|損)|金を(捨|溝)|返金",
            ),
            (
                "金儲け・集金への不満",
                r"金(稼ぎ|儲け|もうけ|目当て|集め|取り|の亡者|を取|をむしり|しか考え|しか見)|守銭奴",
            ),
        ],
    },
}

NEGATION_LEMMAS = {"無い", "ない", "ぬ", "ず"}
SKIP_PARTICLES = {"は", "も", "で"}


def classify(text, word_config):
    # レビュー中の該当語のうち、最初に用法が判定できた出現を採る
    usages = word_config["usages"]
    for match in re.finditer(word_config["pattern"], text):
        start = max(0, match.start() - 15)
        window = text[start : match.end() + 20]
        for label, pattern in usages:
            if re.search(pattern, window):
                return label, window
    match = re.search(word_config["pattern"], text)
    start = max(0, match.start() - EXAMPLE_WINDOW // 2)
    return OTHER_LABEL, text[start : match.end() + EXAMPLE_WINDOW // 2]


def word_usage_tables(datasets):
    summary_rows = []
    example_rows = []
    for word, config in WORD_USAGES.items():
        df = datasets[config["dataset"]]
        has_word = df["review"].fillna("").str.contains(config["pattern"], regex=True)
        target = df[has_word]
        labels = []
        windows = []
        for text in target["review"]:
            label, window = classify(text, config)
            labels.append(label)
            windows.append(window.replace("\n", " "))
        target = target.assign(用法=labels, 文脈=windows)

        usage_order = [label for label, _ in config["usages"]] + [OTHER_LABEL]
        for side in [REC, NOT_REC]:
            side_df = target[target["recommend"] == side]
            for label in usage_order:
                count = int((side_df["用法"] == label).sum())
                summary_rows.append(
                    {
                        "単語": word,
                        "対象": "FPS" if config["dataset"] == "fps" else "全体",
                        "評価区分": side,
                        "用法": label,
                        "件数": count,
                        "割合(%)": round(count / len(side_df) * 100, 1)
                        if len(side_df)
                        else 0.0,
                        "該当語を含むレビュー件数": len(side_df),
                    }
                )
        for label in usage_order:
            samples = target[target["用法"] == label]
            samples = samples.sample(
                min(EXAMPLES_PER_USAGE, len(samples)), random_state=0
            )
            for _, row in samples.iterrows():
                example_rows.append(
                    {
                        "単語": word,
                        "用法": label,
                        "評価区分": row["recommend"],
                        "文脈": row["文脈"],
                    }
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(example_rows)


def is_negated(node):
    # 「良くない」「良くはない」のように、直後 (助詞を1つまで挟む) が否定かを見る
    nxt = node.next
    if nxt and nxt.surface in SKIP_PARTICLES:
        nxt = nxt.next
    if not nxt or not nxt.surface:
        return False
    features = nxt.feature.split(",")
    lemma = features[7] if len(features) > 7 else ""
    return lemma in NEGATION_LEMMAS


def negated_adjective_table(df, lemmas):
    # 単語単位の集計では「良くない」も「良い」と数えるため、否定を伴う割合を確かめる
    tagger = MeCab.Tagger(f"-d {unidic_lite.DICDIR}")
    counts = {(lemma, side): [0, 0, 0] for lemma in lemmas for side in [REC, NOT_REC]}
    for text, side in tqdm(zip(df["review"], df["recommend"]), total=len(df)):
        if not isinstance(text, str):
            continue
        found = {lemma: [False, False] for lemma in lemmas}
        node = tagger.parseToNode(text)
        while node:
            features = node.feature.split(",")
            if features[0] == "形容詞" and len(features) > 7 and features[7] in found:
                state = found[features[7]]
                if is_negated(node):
                    state[1] = True
                else:
                    state[0] = True
            node = node.next
        for lemma, (plain, negated) in found.items():
            if plain or negated:
                counts[(lemma, side)][0] += 1
                counts[(lemma, side)][1] += int(negated)
                counts[(lemma, side)][2] += int(negated and not plain)
    rows = []
    for (lemma, side), (total, any_negated, only_negated) in counts.items():
        rows.append(
            {
                "形容詞": lemma,
                "評価区分": side,
                "含むレビュー件数": total,
                "否定を含む件数": any_negated,
                "否定を含む割合(%)": round(any_negated / total * 100, 1)
                if total
                else 0.0,
                "否定の形でのみ使う件数": only_negated,
                "否定の形でのみ使う割合(%)": round(only_negated / total * 100, 1)
                if total
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def main():
    for path in [ALL_EMOTIONS_CSV, FPS_EMOTIONS_CSV]:
        if not os.path.exists(path):
            print(f"エラー: '{path}' が見つかりません。")
            return
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    datasets = {
        "all": pd.read_csv(ALL_EMOTIONS_CSV, usecols=["review", "recommend"]),
        "fps": pd.read_csv(FPS_EMOTIONS_CSV, usecols=["review", "recommend"]),
    }

    summary, examples = word_usage_tables(datasets)
    print("\n--- 1. 低評価側に偏った語の用法 ---")
    print(summary.to_string(index=False))
    summary.to_csv(
        os.path.join(OUTPUT_DIR, "word_usage_contexts.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    examples.to_csv(
        os.path.join(OUTPUT_DIR, "word_usage_examples.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    print("\n--- 2. 形容詞が否定を伴って使われる割合 ---")
    negation = negated_adjective_table(
        datasets["all"], ["良い", "面白い", "楽しい", "悪い"]
    )
    print(negation.to_string(index=False))
    negation.to_csv(
        os.path.join(OUTPUT_DIR, "adjective_negation.csv"),
        index=False,
        encoding="utf-8-sig",
    )


if __name__ == "__main__":
    main()
