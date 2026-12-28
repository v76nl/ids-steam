import argparse
import os
import re

import MeCab
import pandas as pd
import unidic_lite
from tqdm import tqdm

REVIEWS_PARQUET = "data/topics/reviews.parquet"
OUTPUT_DIR = "data/topics"
FPS = "FPS"

# 規則は docs/segmentation_rules.md (メンバーが作成) に従う

# ① 逆接表現。直前で区切る
# 接続詞として文頭や句読点のあとに来る表現 (文中でも MeCab が接続詞と判定すれば区切る)
CONJUNCTIONS = [
    "それにもかかわらず",
    "しかしながら",
    "それでもなお",
    "さりながら",
    "それなのに",
    "しかるに",
    "ところが",
    "それでも",
    "しかし",
]
# 「とは」で始まる譲歩。「とはいえない」と区別するため、文頭・句読点のあとか、直後に読点が続く場合だけ
CONCESSIVES = ["とはいうものの", "とはいっても", "とはいえ"]
# 接続助詞。MeCab が接続助詞と判定した場合か、文頭・句読点のあとの場合
PARTICLES = ["けれども", "けれど", "けども", "けど", "が"]
# 品詞では見分けにくい表現。語の切れ目に合っていれば区切る
FIXED = ["にもかかわらず", "なのに", "ものの", "のに"]
# 「だ」に続く逆接。「だ」から次の区間にする
AUX_DA = ["だけれども", "だけれど", "だけども", "だけど", "だが"]
# 文頭の「ですが」は 1 つの接続詞として扱う (文中の「ですが」は⑤で「です」の直後に区切る)
DESUGA = "ですが"
# ② 「でも」は文頭か句読点のあとだけ
DEMO = "でも"

# ⑤ 文末表現。直後で区切る
ENDINGS = ["ません", "ました", "でした", "である", "です", "ます"]

# ④ 句読点・記号。直後で区切る (続く閉じかっこは前の区間に含める)
SENTENCE_END = re.compile(r"[。！？!?]+[」』）)]*")
PUNCTUATION = set("。、，．！？!?")
# 連続する逆接表現のあいだに入ってよい文字
BETWEEN = re.compile(r"[、，,\s]*")


def tokenize(text, tagger):
    # MeCab は空白を読み飛ばすため、表層形を本文から探して文字位置を求める
    tokens = []
    pos = 0
    node = tagger.parseToNode(text)
    while node:
        surface = node.surface
        if surface:
            start = text.find(surface, pos)
            if start < 0:
                break
            f = node.feature.split(",")
            tokens.append((start, start + len(surface), surface, f[0], f[1]))
            pos = start + len(surface)
        node = node.next
    return tokens


def quote_mask(text):
    # 「」の内側にある文字の位置
    inside = [False] * len(text)
    depth = 0
    for i, ch in enumerate(text):
        if ch == "「":
            depth += 1
        elif ch == "」":
            depth = max(0, depth - 1)
        elif depth:
            inside[i] = True
    return inside


def at_clause_start(text, pos):
    # 文頭か、句読点・空白のあと
    before = text[:pos].rstrip()
    return not before or before[-1] in PUNCTUATION


def punctuation_cuts(text):
    # 「」の中の「！」「？」では区切らない (「。」は区切る)
    inside = quote_mask(text)
    cuts = set()
    for m in SENTENCE_END.finditer(text):
        marks = text[m.start() : m.end()]
        if inside[m.start()] and "。" not in marks:
            continue
        cuts.add(m.end())
    return cuts


def adversative_matches(text, tokens):
    starts = {t[0]: i for i, t in enumerate(tokens)}
    ends = {t[1] for t in tokens}
    candidates = (
        [(e, "conj") for e in CONJUNCTIONS]
        + [(e, "concessive") for e in CONCESSIVES]
        + [(e, "aux") for e in AUX_DA]
        + [(DESUGA, "desuga")]
        + [(e, "fixed") for e in FIXED]
        + [(e, "particle") for e in PARTICLES]
        + [(DEMO, "demo")]
    )
    candidates.sort(key=lambda c: -len(c[0]))
    matches = []
    next_free = 0
    for start, i in sorted(starts.items()):
        if start < next_free:
            continue
        tok = tokens[i]
        prev = tokens[i - 1] if i > 0 else None
        for expr, kind in candidates:
            end = start + len(expr)
            if not text.startswith(expr, start) or end not in ends:
                continue
            clause_start = at_clause_start(text, start)
            if kind == "conj":
                ok = clause_start or tok[3] == "接続詞"
            elif kind == "concessive":
                ok = clause_start or text[end : end + 1] in ("、", "，", ",")
            elif kind == "particle":
                # 名詞のあとの「が」(私が、会社が) は格助詞なので区切らない
                after_noun = prev is not None and prev[3] in ("名詞", "代名詞")
                ok = not after_noun and (
                    clause_start or tok[4] == "接続助詞" or tok[3] == "接続詞"
                )
            elif kind == "aux":
                ok = clause_start or (tok[2] == "だ" and tok[3] == "助動詞")
            elif kind in ("demo", "desuga"):
                ok = clause_start
            else:
                ok = True
            if ok:
                matches.append((start, end))
                next_free = end
                break
    return matches


def adversative_cuts(text, tokens):
    # 逆接表現の直前で区切る。連続する場合 (あいだが読点や空白だけ) は、最後の表現の直後で区切る
    matches = adversative_matches(text, tokens)
    cuts = set()
    i = 0
    while i < len(matches):
        j = i
        while (
            j + 1 < len(matches)
            and BETWEEN.fullmatch(text[matches[j][1] : matches[j + 1][0]]) is not None
        ):
            j += 1
        if j == i:
            cuts.add(matches[i][0])
        else:
            end = matches[j][1]
            end += len(BETWEEN.match(text, end).group())
            cuts.add(end)
        i = j + 1
    return cuts


def ending_cuts(text, tokens):
    # 「です」「ます」などの直後で区切る。「ませんでした」のように続く場合は最後の直後だけ
    starts = {t[0]: t for t in tokens}
    ends = {t[1] for t in tokens}
    spans = []
    for start, tok in sorted(starts.items()):
        # 文頭の「ですが」「ですから」は接続詞として使われているので、文末表現として区切らない
        if tok[3] != "助動詞" or at_clause_start(text, start):
            continue
        for expr in ENDINGS:
            end = start + len(expr)
            if text.startswith(expr, start) and end in ends:
                spans.append((start, end))
                break
    span_starts = {s for s, _ in spans}
    return {e for _, e in spans if e not in span_starts}


def split_review(text, tagger):
    tokens = tokenize(text, tagger)
    cuts = (
        punctuation_cuts(text)
        | adversative_cuts(text, tokens)
        | ending_cuts(text, tokens)
    )
    segments = []
    last = 0
    for c in sorted(c for c in cuts if 0 < c < len(text)) + [len(text)]:
        piece = text[last:c]
        last = c
        if not piece:
            continue
        # 記号や空白だけの区間は、前の区間につなげる
        if segments and not re.search(r"\w", piece):
            segments[-1] += piece
        else:
            segments.append(piece)
    return segments


def build_segments(reviews):
    tagger = MeCab.Tagger(f"-d {unidic_lite.DICDIR}")
    rows = []
    for r in tqdm(reviews.itertuples(index=False), total=len(reviews), desc="分割"):
        for i, seg in enumerate(split_review(r.review, tagger), start=1):
            rows.append((r.review_no, r.game_title, i, seg, len(seg), r.review_id))
    return pd.DataFrame(
        rows,
        columns=[
            "レビューID",
            "ゲームタイトル",
            "区間番号",
            "分割した原文",
            "文字数",
            "照合用ID",
        ],
    )


def main():
    parser = argparse.ArgumentParser(
        description="FPS レビューを、メンバーが定めた区切りの規則で区間に分ける"
    )
    parser.parse_args()
    reviews = pd.read_parquet(REVIEWS_PARQUET)
    reviews = reviews[reviews["group"] == FPS].reset_index(drop=True)
    segments = build_segments(reviews)

    # 区間をつなぐと元の本文に戻ることを確かめる
    joined = segments.groupby("レビューID", sort=False)["分割した原文"].agg("".join)
    original = reviews.set_index("review_no")["review"]
    mismatch = (joined != original.reindex(joined.index)).sum()
    if mismatch or len(joined) != len(reviews):
        raise SystemExit(f"元の本文に戻らないレビューがある: {mismatch}件")

    segments = segments.sort_values(["レビューID", "区間番号"], ignore_index=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, "fps_review_segments.csv")
    segments.to_csv(path, index=False, encoding="utf-8-sig")
    per_review = segments.groupby("レビューID").size()
    print(f"保存: {path} ({len(reviews)}レビュー, {len(segments)}区間)")
    print(
        f"1レビューあたりの区間数: 中央値 {per_review.median():.0f}, 最大 {per_review.max()}"
    )
    print(
        f"区間の文字数: 中央値 {segments['文字数'].median():.0f}, 最大 {segments['文字数'].max()}"
    )


if __name__ == "__main__":
    main()
