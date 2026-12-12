import json
from functools import cache

import numpy as np
import pandas as pd
from lingua import Language, LanguageDetectorBuilder

# 日本語判定 (Lingua) で、本文中の日本語部分の割合がこれ以上なら日本語レビューとみなす
JAPANESE_SHARE_THRESHOLD = 0.5

# 感情スコアは WRIME の強度 (0: なし〜3: 強) を3で割った値。どの感情も
# 四捨五入すると0 (元の尺度で0.5未満) になるレビューを「感情なし」とする
NEUTRAL_MAX_SCORE = 0.5 / 3
NEUTRAL_LABEL = "なし"

# Steamレビューに現れやすい言語に候補を絞る (候補を絞るほど判定精度が上がる)
LINGUA_CANDIDATE_LANGUAGES = [
    Language.JAPANESE,
    Language.CHINESE,
    Language.ENGLISH,
    Language.KOREAN,
    Language.RUSSIAN,
    Language.SPANISH,
    Language.FRENCH,
    Language.GERMAN,
    Language.PORTUGUESE,
    Language.VIETNAMESE,
    Language.THAI,
    Language.UKRAINIAN,
    Language.POLISH,
    Language.TURKISH,
    Language.ITALIAN,
    Language.INDONESIAN,
]


def load_metadata(json_path):
    # games.jsonを高速検索用の辞書に変換
    metadata_map = {}
    with open(json_path, "r", encoding="utf-8") as file_obj:
        raw_json = json.load(file_obj)

        if isinstance(raw_json, list):
            for item in raw_json:
                app_id = str(item.get("appid", item.get("AppID", "")))
                metadata_map[app_id] = {
                    "title": item.get("name", item.get("title", "Unknown")),
                    "genres": item.get("genres", []),
                }
        elif isinstance(raw_json, dict):
            for app_id, item in raw_json.items():
                metadata_map[str(app_id)] = {
                    "title": item.get("name", item.get("title", "Unknown")),
                    "genres": item.get("genres", []),
                }
    return metadata_map


def read_csv_safely(file_path, encodings_to_try=None):
    # 複数の文字コードを試してデータフレームを安全に読み込む
    # ISO-8859-1等の1バイト文字コードはどんなバイト列も読めてしまい、
    # 日本語が文字化けしたまま通るため候補に入れない (読めなければNoneを返す)
    if encodings_to_try is None:
        encodings_to_try = ["utf-8-sig", "cp932"]

    for encoding_type in encodings_to_try:
        try:
            reviews_df = pd.read_csv(file_path, encoding=encoding_type)
            return reviews_df
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    return None


def apply_japanese_filter(reviews_df):
    # 高精度日本語判定ロジックを適用してマスクを返す
    if reviews_df is None or reviews_df.empty or "review" not in reviews_df.columns:
        return pd.Series([False] * len(reviews_df)) if reviews_df is not None else None

    # レビュー本文の列から欠損値を除外するための準備
    review_series = reviews_df["review"].fillna("")

    # pandas 3 の文字列型 (pyarrow) の正規表現は \u の書き方を受け付けないため、Python の文字列で文字そのものに変換して渡す
    has_continuous_hiragana = review_series.str.contains(
        "[\u3040-\u309F]{2,}", regex=True
    )
    kana_character_count = review_series.str.count("[\u3040-\u309F\u30A0-\u30FF]")
    total_review_length = review_series.str.len().replace(0, 1)
    kana_density_ratio = kana_character_count / total_review_length

    is_japanese_mask = (
        has_continuous_hiragana
        & (kana_character_count >= 10)
        & (kana_density_ratio >= 0.05)
    )
    return is_japanese_mask


def add_emotion_summary_columns(df, emotions):
    # score_<感情> 列 (回帰モデルの感情強度) から構成比・第1位感情・上位3感情を算出
    score_cols = [f"score_{e}" for e in emotions]
    scores = df[score_cols].to_numpy(dtype=float)
    is_neutral = scores.max(axis=1) < NEUTRAL_MAX_SCORE

    # 回帰値は負になり得るため、0未満を0として構成比を計算する。
    # 感情なしの行は構成比に意味がないため空欄にする
    clipped = np.clip(scores, 0, None)
    row_sums = clipped.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratios = np.where(
            (row_sums > 0) & ~is_neutral[:, None], clipped / row_sums * 100, np.nan
        )
    for i, emotion in enumerate(emotions):
        df[f"ratio_{emotion}_pct"] = np.round(ratios[:, i], 1)

    order = np.argsort(-scores, axis=1, kind="stable")
    names = np.array(emotions)
    df["primary_emotion"] = np.where(is_neutral, NEUTRAL_LABEL, names[order[:, 0]])
    df["emotion_ranking"] = [
        " > ".join(f"{names[j]}({row[j]:.2f})" for j in idx[:3])
        for row, idx in zip(scores, order)
    ]
    return df


@cache
def _language_detector():
    return LanguageDetectorBuilder.from_languages(*LINGUA_CANDIDATE_LANGUAGES).build()


def japanese_share(text):
    # 本文を言語ごとの区間に分け、日本語と判定された区間の文字数の割合を返す
    if not isinstance(text, str):
        return 0.0
    normalized = " ".join(text.split())
    if not normalized:
        return 0.0

    segments = _language_detector().detect_multiple_languages_of(normalized)
    total = sum(seg.end_index - seg.start_index for seg in segments)
    if total == 0:
        return 0.0
    japanese = sum(
        seg.end_index - seg.start_index
        for seg in segments
        if seg.language == Language.JAPANESE
    )
    return japanese / total
