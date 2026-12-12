import argparse
import gc
import logging
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import data_processor

# エクマンの基本6感情
EKMAN_EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "disgust"]

# WRIME感情ラベルの日本語マッピング
EMOTION_LABELS_JP = {
    "joy": "喜び",
    "sadness": "悲しみ",
    "anger": "怒り",
    "fear": "恐怖",
    "surprise": "驚き",
    "disgust": "嫌悪",
    "anticipation": "期待",
    "trust": "信頼",
}

MAIN_EMOTIONS_JP = [EMOTION_LABELS_JP[e] for e in EKMAN_EMOTIONS]

# スコアはモデルの全8感情を保存し、構成比・第1位感情はエクマンの6感情で算出する
ALL_EMOTIONS_JP = list(EMOTION_LABELS_JP.values())

# モデルは128トークン以下のSNS投稿で学習されているため、長いレビューは
# 文の切れ目で128トークン以下の区間に分けて推論し、トークン数で重み付け平均する
MODEL_MAX_TOKENS = 128
# モデルが更新されても同じ結果を再現できるよう、使った版 (Hugging Face のコミット) を固定する
MODEL_REVISION = "4017945a83921e59f7c55b8294ca418a97ee567f"
SENTENCE_END = re.compile(r"(?<=[。．！？!?\n])")


def setup_logger(log_file: str):
    logger = logging.getLogger("EmotionAnalyzer")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "[%(asctime)s][%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ログファイル出力
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # 標準出力
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


class EmotionAnalyzer:
    def __init__(
        self, model_name: str = "neuralnaut/deberta-wrime-emotions", logger=None
    ):
        self.logger = logger or logging.getLogger("EmotionAnalyzer")
        self.logger.info(f"感情分析モデル ({model_name}) を初期化中……")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # CPUマルチスレッド最適化 (Intel Xeon Sapphire Rapids 8コア対応)
        if self.device == "cpu":
            num_cores = os.cpu_count() or 8
            torch.set_num_threads(num_cores)
            self.logger.info(
                f"PyTorch CPU並列処理スレッド数を {num_cores} に設定しました (Intel AMX / AVX-512 最適化)"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=MODEL_REVISION
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, revision=MODEL_REVISION
        ).to(self.device)
        self.model.eval()

        self.id2label = self.model.config.id2label
        self.logger.info(f"モデル初期化完了 (使用デバイス: {self.device})")

    def split_into_chunks(self, text: str) -> list[list[int]]:
        # 全文を一度だけトークン化し (短文は区切らない場合と同じ入力になる)、
        # 文を順に詰めて区間を作る。1文が上限を超える場合だけトークン単位で切る
        limit = MODEL_MAX_TOKENS - 2  # [CLS] と [SEP] の分
        encoded = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        sentence_ends = [m.end() for m in SENTENCE_END.finditer(text)]
        sentences = []
        sentence = []
        boundary = 0
        for token_id, (_, token_end) in zip(
            encoded["input_ids"], encoded["offset_mapping"], strict=True
        ):
            while boundary < len(sentence_ends) and sentence_ends[boundary] < token_end:
                boundary += 1
                if sentence:
                    sentences.append(sentence)
                    sentence = []
            sentence.append(token_id)
        if sentence:
            sentences.append(sentence)

        chunks = []
        current = []
        for ids in sentences:
            if current and len(current) + len(ids) > limit:
                chunks.append(current)
                current = []
            while len(ids) > limit:
                chunks.append(ids[:limit])
                ids = ids[limit:]
            current += ids
        if current or not chunks:
            chunks.append(current)
        return chunks

    def process_batch(self, batch_texts: list) -> tuple[list, list]:
        chunk_inputs = []
        owners = []
        weights = []
        for review_idx, text in enumerate(batch_texts):
            for chunk in self.split_into_chunks(text):
                chunk_inputs.append(
                    [self.tokenizer.cls_token_id, *chunk, self.tokenizer.sep_token_id]
                )
                owners.append(review_idx)
                weights.append(max(len(chunk), 1))

        # モデルは回帰 (problem_type=regression) で感情強度を直接出力するため、
        # sigmoid等の活性化関数はかけずに出力値をそのまま使う
        chunk_scores = []
        for start in range(0, len(chunk_inputs), len(batch_texts)):
            inputs = self.tokenizer.pad(
                {"input_ids": chunk_inputs[start : start + len(batch_texts)]},
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                chunk_scores.append(self.model(**inputs).logits.cpu().numpy())
        scores = np.vstack(chunk_scores)

        owners = np.array(owners)
        weights = np.array(weights, dtype=float)
        weighted_sum = np.zeros((len(batch_texts), scores.shape[1]))
        np.add.at(weighted_sum, owners, scores * weights[:, None])
        total_weight = np.bincount(owners, weights=weights, minlength=len(batch_texts))
        scores_batch = weighted_sum / total_weight[:, None]
        chunk_counts = np.bincount(owners, minlength=len(batch_texts)).tolist()

        results = []
        for scores in scores_batch:
            record = {}
            for idx, score in enumerate(scores):
                raw_label = self.id2label.get(idx, f"label_{idx}").lower()
                jp_label = EMOTION_LABELS_JP.get(raw_label, raw_label)
                record[jp_label] = float(score)
            results.append(record)
        return results, chunk_counts

    def analyze_dataframe_incremental(
        self,
        df: pd.DataFrame,
        output_csv: str,
        text_column: str = "review",
        batch_size: int = 64,
        save_interval: int = 1000,
        start_index: int = 0,
    ):
        total_items = len(df)
        self.logger.info(
            f"処理対象件数: {total_items} 件 (開始位置: {start_index} 件目から)"
        )

        is_first_write = (start_index == 0) or (not os.path.exists(output_csv))
        texts = df[text_column].fillna("").astype(str).tolist()

        buffer_rows = []

        with tqdm(
            total=total_items, initial=start_index, desc="感情分析進捗", unit="件"
        ) as pbar:
            for i in range(start_index, total_items, batch_size):
                batch_end = min(i + batch_size, total_items)
                batch_texts = texts[i:batch_end]
                batch_df = df.iloc[i:batch_end].copy()

                try:
                    scores_records, chunk_counts = self.process_batch(batch_texts)
                    scores_df = pd.DataFrame(scores_records)
                    batch_df["n_chunks"] = chunk_counts

                    for emotion in ALL_EMOTIONS_JP:
                        batch_df[f"score_{emotion}"] = scores_df[emotion].values.round(
                            4
                        )

                    batch_df = data_processor.add_emotion_summary_columns(
                        batch_df, MAIN_EMOTIONS_JP
                    )

                    buffer_rows.append(batch_df)

                except Exception as e:
                    # バッチを飛ばすと出力行数と入力位置がずれ、途中再開時に別の行へ
                    # スコアが付いてしまうため、保存済みの位置で停止する
                    self.logger.error(
                        f"バッチ [{i}:{batch_end}] 処理中にエラーが発生しました: {e}. {i} 件目で停止します。"
                    )
                    if buffer_rows:
                        pd.concat(buffer_rows, ignore_index=True).to_csv(
                            output_csv,
                            mode="a" if not is_first_write else "w",
                            index=False,
                            header=is_first_write,
                            encoding="utf-8-sig",
                        )
                    raise

                pbar.update(len(batch_texts))

                # 一定件数ごとにディスク追記保存 & メモリ解放 (OOM防止)
                if (
                    len(buffer_rows) * batch_size >= save_interval
                    or batch_end == total_items
                ):
                    if buffer_rows:
                        chunk_df = pd.concat(buffer_rows, ignore_index=True)
                        chunk_df.to_csv(
                            output_csv,
                            mode="a" if not is_first_write else "w",
                            index=False,
                            header=is_first_write,
                            encoding="utf-8-sig",
                        )
                        is_first_write = False
                        buffer_rows.clear()
                        gc.collect()
                        self.logger.info(
                            f"チェックポイント保存: {batch_end}/{total_items} 件完了 -> '{output_csv}'"
                        )


def main():
    parser = argparse.ArgumentParser(
        description="Steam日本語レビュー 感情分析スクリプト (長時間バッチ対応版)"
    )
    parser.add_argument(
        "sample_size",
        type=int,
        nargs="?",
        default=None,
        help="分析件数 (未指定の場合は全件分析)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="推論バッチサイズ (デフォルト: 64)"
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=100,
        help="中間追記保存の件数インターバル (デフォルト: 100)",
    )
    parser.add_argument(
        "--no-resume", action="store_true", help="途中再開を行わず最初から上書き実行"
    )
    args = parser.parse_args()

    input_csv = "data/japanese_steam_reviews.csv"
    log_file = "data/analyze_emotions.log"
    logger = setup_logger(log_file)

    if not os.path.exists(input_csv):
        logger.error(
            f"入力ファイル '{input_csv}' が存在しません。先に main.py を実行してください。"
        )
        return

    logger.info(f"入力データ '{input_csv}' を読み込んでいます……")
    df_raw = pd.read_csv(input_csv)

    if df_raw.empty or "review" not in df_raw.columns:
        logger.error("エラー: レビューデータが空であるか、'review' 列が存在しません。")
        return

    total_count = len(df_raw)

    if args.sample_size is not None and args.sample_size > 0:
        actual_sample_size = min(args.sample_size, total_count)
        df_target = df_raw.sample(n=actual_sample_size, random_state=42).reset_index(
            drop=True
        )
        output_csv = "data/japanese_steam_reviews_emotion_sample.csv"
        logger.info(
            f"全 {total_count} 件中、指定された {actual_sample_size} 件をサンプリング分析します。"
        )
    else:
        df_target = df_raw.reset_index(drop=True)
        actual_sample_size = total_count
        output_csv = "data/japanese_steam_reviews_emotions.csv"
        logger.info(f"全件分析処理を開始します (合計 {total_count} 件)。")

    # チェックポイント（途中再開）機能
    start_index = 0
    if not args.no_resume and os.path.exists(output_csv):
        try:
            existing_df = pd.read_csv(output_csv)
            start_index = len(existing_df)
            if start_index >= actual_sample_size:
                logger.info(
                    f"すでに全処理 ({start_index}/{actual_sample_size} 件) が完了しています。'{output_csv}' をご確認ください。"
                )
                return
            logger.info(
                f"既存の出力ファイル '{output_csv}' を検出しました。{start_index} 件目から処理を自動再開します。"
            )
        except Exception as err:
            logger.warning(
                f"既存出力ファイルの読み込みに失敗したため、最初から実行します: {err}"
            )
            start_index = 0

    analyzer = EmotionAnalyzer(logger=logger)
    analyzer.analyze_dataframe_incremental(
        df_target,
        output_csv=output_csv,
        text_column="review",
        batch_size=args.batch_size,
        save_interval=args.save_interval,
        start_index=start_index,
    )

    logger.info(f"すべての処理が完了しました。出力ファイル: '{output_csv}'")


if __name__ == "__main__":
    main()
