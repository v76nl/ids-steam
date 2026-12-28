# Steam レビュー分析スクリプト群

Steamユーザーレビューデータセットから日本語レビューを抽出・解析するスクリプト群。
iDS (AI・データサイエンス演習) ゼミでの研究。

## 概要

Mendeley DataのSteamデータセット (games.jsonおよびsteam_data.zip) を自動取得し、高精度な判定ロジックを用いて日本語レビューを抽出・集約します。
また、Hugging Faceの感情分析モデルを用いて6つの基本感情軸 (喜び・怒り・嫌悪・悲しみ・恐怖・驚き) での感情分析および形態素解析による頻出語分析 (名詞・形容詞) を実施可能です。

- 言語: Python 3
- パッケージマネージャー: uv
- データ出典: <https://data.mendeley.com/datasets/jxy85cr3th/2>

今後の研究の目的・問い・手順は [docs/research_plan.md](docs/research_plan.md) にまとめている。参考文献の書誌情報は [docs/references.md](docs/references.md) にまとめている。

## 構造

```text
ids-steam
├── data/
│   ├── games.json                      - ゲームメタデータ (65,686件)
│   ├── steam_data/                     - 解凍後の全レビューCSV
│   ├── japanese_steam_reviews.csv      - 抽出後の日本語レビューCSV
│   ├── japanese_steam_reviews_emotions.csv - 全件感情分析結果CSV (25.2万件)
│   ├── japanese_steam_reviews_emotion_sample.csv - サンプル感情分析結果CSV
│   ├── analyze_emotions.log            - 感情分析の進捗・エラーログ
│   ├── fps/                            - FPSタイトルに絞った日本語レビュー (感情分析結果付き) とタイトル一覧
│   ├── insights/                       - Recommended比較・プレイ時間・ジャンル別感情分析・頻出語集計CSV
│   ├── visualization/                  - ダッシュボード用に整形した集計CSV
│   └── topics/                         - 話題分析用のレビュー表とトークン表 (Parquet)
├── 01_download_data.py                 - データ自動取得・解凍スクリプト
├── 02_extract_japanese_reviews.py      - 日本語レビュー抽出・集約処理
├── 03_analyze_emotions.py              - 感情分析処理 (OOM防止追記保存・途中再開レジューム・nohup対応)
├── 04_analyze_review_correlations.py   - Recommended/Not Recommended比較・プレイ時間別感情相関の集計
├── 05_analyze_genre_emotions.py        - ジャンル別の感情抽出
├── 06_analyze_genre_playtime_correlations.py - ジャンル別の相関分析 (全体・推薦の有無別)
├── 07_analyze_frequent_words.py        - 頻出語 (複合名詞および形容詞原形、否定形は別の語) の抽出・パーセンテージ算出
├── 08_extract_fps_reviews.py           - FPSタイトル (FPSタグ5位以内かつAction) のレビュー抽出
├── 09_recover_raw_emotion_scores.py    - 旧版03のsigmoid適用済みスコアを回帰値へ戻す変換 (1回限りの移行用)
├── 10_filter_non_japanese_reviews.py   - 旧版02で抽出した既存CSVに言語判定 (注1の二次フィルター) を後からかける (1回限りの移行用)
├── 12_analyze_fps_reviews.py          - FPSレビューの分析 (FPS以外のActionとの比較・プレイ時間相関・タイトル別・頻出語)
├── 13_analyze_word_contexts.py        - 低評価側に偏った語の本文での使われ方と、形容詞の否定形の割合
├── 14_sample_emotion_validation.py    - 感情モデルの判定を確かめるためのサンプルと判定用シートの作成
├── 15_evaluate_emotion_validation.py  - 人手の判定とモデルの判定の一致度 (一致率・κ係数) の計算
├── 16_build_token_table.py           - 話題分析の土台。レビューに review_id を付け、形態素解析の結果をトークン表として保存
├── 17_analyze_fps_keyness.py         - 問い1: FPS と FPS 以外の Action を比べた特徴語分析 (対数尤度比・タイトル均等での確認・レビュー例)
├── 18_split_review_segments.py       - FPS のレビューを、区切りのルールに従って区間に分ける
├── 19_classify_segments.py           - 区間ごとのカテゴリ・肯否・要望を、ローカル LLM (Ollama) で判定
├── 20_analyze_fps_playtime.py        - FPS のタイトルごとのプレイ時間の分布と、上位 20% のレビューの特徴 (推薦率・文字数・話題語)
├── 21_analyze_categories.py          - 判定をレビュー単位にまとめ、推薦とプレイ時間との結び付きを集計
├── 22_build_category_report.py       - カテゴリの集計を 1 枚の HTML にまとめる
├── 23_export_category_report.py      - その HTML から PDF と画像を作る
├── 90_prepare_visualization_data.py   - 集計結果をダッシュボード用のCSVに整形し、単体で開けるページを生成
├── category_results/                  - カテゴリ判定の結果 (AI による仮の結果、※注8)。本文は含まない
├── docs/
│   ├── segmentation_rules.md           - 文章の区切りルール
│   ├── category_definitions.md         - カテゴリ・肯否・要望の定義表
│   ├── category_validation.md          - AI の判定を人の判定と比べる手順と、集計の手順
│   ├── references.md                   - 参考文献の書誌情報 (題名・著者・掲載先・URL)
│   └── research_plan.md                - 研究計画 (グループの合意事項と、問い・手順の提案)
├── validation/
│   ├── guideline.md                    - 感情の判定ガイドライン (手順とラベルの基準)
│   └── labels_<名前>.csv               - 各判定者のラベル (sample_id・label・memo のみで、本文は含まない)
├── visualization/
│   ├── index.html                      - 分析結果のダッシュボード。ブラウザで直接開ける (90が生成、※注4)
│   ├── dashboard.html                  - ダッシュボードのページ本体 (グラフの描画処理)
│   ├── page_shell.html                 - index.html の外枠 (配色・データの読み込み)
│   └── vendor/                         - グラフ描画ライブラリ d3 (v7.9.2) とそのライセンス
├── data_processor.py                   - 共通データ処理・ファイルI/O用モジュール
├── stats_utils.py                      - 検定・信頼区間・効果量・多重比較補正の共通モジュール (※注3)
├── analysis_report.md                  - 各種分析結果・知見をまとめたレポート
└── readme.md
```

## 実行方法

番号の順に実行すると、データの取得から分析までを一貫して行えます。`09` と `10` は旧版のデータを移行するためのもので、通常は実行しません。`90` は集計結果を集めてダッシュボードを作るので、ほかの分析のあとに実行します (`11` は欠番)。

| 処理 | コマンド | 実行内容 |
| --- | --- | --- |
| **データ取得** | `uv run 01_download_data.py` | Mendeleyからデータのダウンロードおよび解凍を実行 (初回のみ) |
| **日本語レビュー抽出** | `uv run 02_extract_japanese_reviews.py` | 全レビューCSVから日本語レビューを抽出して `japanese_steam_reviews.csv` へ保存 |
| **感情分析** | `uv run 03_analyze_emotions.py` | `japanese_steam_reviews.csv` の全件に対して感情分析を実行 (CUDA対応GPUがあれば自動で使用。GPUなしのVPSでは約30時間) |
| **推薦の有無別の比較** | `uv run 04_analyze_review_correlations.py` | Recommended / Not Recommended の感情比較およびプレイ時間別感情相関の定量分析 |
| **ジャンル別の感情** | `uv run 05_analyze_genre_emotions.py` | ゲームジャンル別の感情プロファイルおよび評価構成の集計分析 |
| **ジャンル別の相関** | `uv run 06_analyze_genre_playtime_correlations.py` | 各ゲームジャンル内でのプレイ時間と感情割合の相関分析 (全体と、Recommended / Not Recommended 別) |
| **頻出語** | `uv run 07_analyze_frequent_words.py` | 頻出語 (複合名詞および形容詞原形) の抽出とパーセンテージ算出。「面白くない」のような否定形は「面白い」と別の語として数える |
| **FPS抽出** | `uv run 08_extract_fps_reviews.py` | FPSタグが票数5位以内かつジャンルにActionを含むタイトルのレビューを `data/fps/` へ抽出 (`--max-rank`, `--genre` で条件変更可) |
| **FPS分析** | `uv run 12_analyze_fps_reviews.py` | FPSのレビューを FPS以外のAction と比べ、プレイ時間との相関・タイトル別の感情・頻出語を集計して `data/fps/insights/` へ保存 (FPS抽出の後に実行) |
| **語の文脈** | `uv run 13_analyze_word_contexts.py` | 「期待」「チーター」「起動」「金」の本文での用法の分類と、「良い」「面白い」などが否定の形で使われる割合を `data/insights/` へ保存 (FPS抽出の後に実行) |
| **妥当性確認** | `uv run 14_sample_emotion_validation.py` → 判定 → `uv run 15_evaluate_emotion_validation.py` | Recommended / Not Recommended から100件ずつ選んだ判定用シートを作り、人手のラベルとモデルの1位の感情を比べる (手順は `validation/guideline.md`) |
| **話題分析の準備** | `uv run 16_build_token_table.py` | FPS と FPS 以外の Action のレビューに `review_id` を付け、形態素解析の結果をトークン表として `data/topics/` へ保存する (※注5) |
| **FPS の特徴語** | `uv run 17_analyze_fps_keyness.py` | 16 のトークン表から複合名詞を作り、FPS に特有の話題語を取り出して `data/topics/insights/` へ保存する (※注6) |
| **区間に分ける** | `uv run 18_split_review_segments.py` | FPS のレビューを [区切りのルール](docs/segmentation_rules.md) で分け、`data/topics/fps_review_segments.csv` へ保存する (16 の出力が必要) |
| **カテゴリの判定** | `python3 19_classify_segments.py docs/category_definitions.md data/topics/fps_review_segments.csv <出力フォルダ>` | Ollama の `gemma4:26b-a4b` で判定する。止まっても同じコマンドで続きから再開できる (RTX 5060 Ti で約 6 時間半) |
| **長く遊んだ人の特徴** | `uv run 20_analyze_fps_playtime.py` | レビュー 50 件以上の FPS タイトルごとに、プレイ時間の上位 20% と残りを比べて `data/topics/insights/` へ保存する (16 の出力が必要) |
| **カテゴリの集計** | `uv run 21_analyze_categories.py category_results/labels.jsonl data/topics/fps_review_segments.csv category_results` | 判定を集計して `category_results/` へ保存する (※注8) |
| **カテゴリの図** | `uv run 22_build_category_report.py` → `uv run --with pymupdf 23_export_category_report.py <Edge か Chrome の実行ファイル> <作業用フォルダ>` | 集計結果から HTML と、PDF・画像を作る |
| **可視化** | `uv run 90_prepare_visualization_data.py` | 04〜07 の集計結果と、FPS 分析 (12)・妥当性確認 (15) の結果をダッシュボード用のCSVに整形して `data/visualization/` へ保存し、`visualization/index.html` を作り直す (※注4) |
| (テスト) | `uv run 03_analyze_emotions.py 100` | 指定件数 (例: 100件) をランダム抽出して感情分析を実行 |

### コードの自動整形・静的解析 (Ruff)

コードの品質保持および自動整形のコマンド:

```bash
# コードの不備チェックおよび自動修正
uv run ruff check --fix .

# コードの自動フォーマット
uv run ruff format .
```

### バックグラウンド実行 (SSH切断・OOM対策)

長時間かかる処理を安全に完走させるため、`nohup` での実行を推奨します。

```bash
# 03 のバックグラウンド実行
nohup uv run 03_analyze_emotions.py > data/analyze_emotions.log 2>&1 &

# リアルタイムの進捗ログ確認
tail -f data/analyze_emotions.log
```

## データ構造・レポート

### 処理結果ファイル・分析レポート

| ファイル名 | 説明 |
| --- | --- |
| [analysis_report.md](analysis_report.md) | 分析レポートメモ: 分析方法、感情比較、プレイ時間相関、ジャンル別感情特性、入力長の感度分析、頻出名詞・形容詞分析の総合レポート |
| `data/japanese_steam_reviews.csv` | 高精度フィルター (※注1) により抽出された日本語レビューデータ |
| `data/japanese_steam_reviews_emotions.csv` | 全件感情分析結果 (8感情スコア・6感情の割合(%)・ランキング) (※注2) |
| `data/japanese_steam_reviews_emotions_sigmoid.csv` | 旧版 (sigmoid適用済みスコア) のバックアップ。`09` 実行時に作成 |
| `data/japanese_steam_reviews_emotions_maxlen512.csv` | 512トークンまで一括入力していた旧版の感情分析結果のバックアップ (感度分析用) |
| `data/*_before_langfilter.csv` | 言語判定で除外する前の日本語レビューCSV・感情CSVのバックアップ。`10` 実行時に作成 |
| `data/insights/frequent_nouns.csv` | 頻出名詞 (複合名詞) の抽出結果および出現件数・割合(%) |
| `data/insights/frequent_adjectives.csv` | 頻出形容詞 (基本形/原形) の抽出結果および出現件数・割合(%) |
| `data/insights/` | Recommended 比較、プレイ時間帯別、ジャンル別感情相関の集計結果ディレクトリ |
| `data/insights/recommend_emotion_tests.csv` | Recommended / Not Recommended 間の感情割合の差 (95%CI・効果量・Holm補正p値) |
| `data/insights/genre_emotion_stats.csv` | ジャンル別の感情割合 (95%CI・推薦率調整済み平均) |
| `data/insights/word_usage_contexts.csv` | 低評価側に偏った語の用法別の件数・割合 (用例は `word_usage_examples.csv`) |
| `data/insights/adjective_negation.csv` | 形容詞が否定の形 (「面白くない」など) で使われる割合 |
| `data/validation/annotation_sheet.csv` | 判定用シート (本文のみ。モデルの結果と推薦の有無は載せない) |
| `data/validation/sample_key.csv` | サンプルのモデルの判定と推薦の有無 (判定が終わるまで見ない) |
| `data/validation/validation_summary.csv` | 判定者・モデルの組ごとの一致率とκ係数 |
| `data/topics/reviews.parquet` | 話題分析の対象レビュー (`review_id`・`review_no`・グループ・推薦の有無・プレイ時間・Early Access・基本無料かどうか・本文) |
| `data/topics/insights/fps_keyness.csv` | 語ごとの出現率・log2比・対数尤度比・Holm補正後のp値・出現タイトル数・最多タイトルの占有率・タイトル均等での出現率 |
| `data/topics/insights/fps_keyness_examples.csv` | FPS で多い上位30語のレビュー例 (なるべく別のタイトルから3件ずつ) |
| `data/topics/insights/fps_keyness_sensitivity.csv` | 出現レビュー数の下限を 30・50・100 件に変えたときの上位30語の重なり |
| `data/topics/tokens.parquet` | 形態素解析の結果 (`review_id`・位置・表層・品詞・見出し語)。1レビュー1回だけ解析し、後続の分析はこの表を使う |
| `data/visualization/` | ダッシュボード用のCSV (推薦の有無別の1位の感情、プレイ時間相関、ジャンル別・FPS の否定的な感情、形容詞のオッズ比、人手の判定との一致度、入力長の感度分析) |
| `data/fps/japanese_fps_reviews.csv` | FPSタイトルの日本語レビュー (12,426件 / 372タイトル) |
| `data/fps/japanese_fps_reviews_emotions.csv` | 上記の感情分析結果付き版 |
| `data/fps/fps_appids.csv` | 条件に合うタイトル一覧 (FPSタグ順位・上位タグ・日本語レビュー件数) |
| `data/fps/insights/` | FPS分析の結果 (グループ別の推薦率と感情・FPS以外のActionとの検定・1位の感情・プレイ時間相関・タイトル別プロファイル・頻出語) |

### games.jsonのデータと構造

2020年1月から2024年12月までにSteamでリリースされた65,686タイトルのメタデータ。AppIDをキーとするJSON構造。

- **基本情報**: AppID, タイトル, リリース日, 価格情報
- **属性情報**: ジャンル, カテゴリ, 対応言語, 年齢制限

### steam_data.zipのデータと構造

3,100万件以上のユーザーレビュー (レビュー数25件未満のタイトルは除外)。解凍後は `AppID_レビュー数.csv` の形式で個別格納。

- **CSVデータ項目**: `user`, `playtime`, `post_date`, `helpfulness`, `review`, `recommend`, `early_access_review`, `appid`, `game_title`, `genres`, `source_file`
- **プレイ時間 (`playtime`) の定義**: レビューを書いた時点の値ではなく、データを集めた時点 (2024 年 11 月〜2025 年 1 月) までの累計である可能性が高い。理由は次のとおり
  - データセットの説明 ([Mendeley Data](https://data.mendeley.com/datasets/jxy85cr3th/2)) によると、レビューは [steam-review-scraper](https://pypi.org/project/steam-review-scraper/) (0.1.0) で Steam のコミュニティページから集めた
  - そのソースコード ([GitHub](https://github.com/Zhihan-Zhu/steam-review-scraper) の `steam_review_scraper/scraper.py`) は、レビュー欄の時間表示 (`div.hours`) の先頭の数字を取り出している
  - コミュニティページの時間表示は、通常「◯ hrs on record」(閲覧時点の累計) である。ツールの README にも「total playtime」とある
  - ただし、集めた当時のページの表記は確かめていない。ソースコードは GitHub の master ブランチを読んだもので、配布されている 0.1.0 と同じかは照らし合わせていない

---

- 注1：日本語判定フィルター (`data_processor.py`)。次の2段階で判定する
  - 一次フィルター (候補の絞り込み): 次をすべて満たす
    - 連続したひらがな2文字以上を含む
    - かな (ひらがな・カタカナ) の総文字数が10文字以上
    - レビュー全体における「かな密度」が 5% 以上
  - 二次フィルター (言語判定): 言語判定ライブラリ [Lingua](https://github.com/pemistahl/lingua-py) で本文を言語ごとの区間に分け、日本語と判定された部分の文字数の割合 (`ja_share`) が 0.5 以上の行を残す
    - かな密度だけでは、日本語が少し混ざった中国語・英語レビューが残り、漢字の多い短い日本語レビューは落ちるため
    - 候補言語はSteamレビューに現れやすい16言語に絞っている (`LINGUA_CANDIDATE_LANGUAGES`)
- 注2：感情スコアの定義 (`03_analyze_emotions.py`, `data_processor.py`)
  - `score_<感情>`: モデル (`neuralnaut/deberta-wrime-emotions`, 回帰モデル) が出力する感情強度そのもの。負の値もとり得る
    - モデルが出力する8感情 (エクマンの6感情 + 期待・信頼) をすべて保存する
    - モデルは128トークン以下の短文 (WRIME) で学習されているため、長いレビューは文の切れ目で128トークン以下の区間に分けて推論し、区間のトークン数で重み付け平均する。区間数は `n_chunks` 列
    - 出力は WRIME の強度 (0: なし〜3: 強) を3で割った値
  - `ratio_<感情>_pct`: 0未満を0とみなした6感情 (期待・信頼を除く) の構成比。感情なしのレビューは空欄
  - `primary_emotion`: 6感情のうち強度が最大の感情。6感情すべてが元の尺度で0.5未満 (四捨五入で「なし」、正規化後 1/6 未満) のレビューは `なし` (`NEUTRAL_MAX_SCORE`)
- 注3：統計処理 (`stats_utils.py`)
  - 同じゲームのレビューは似た傾向を持ち独立ではないため、平均の95%信頼区間はゲーム (appid) 単位で再標本化するブートストラップ (1,000回) で求める
  - 件数が多くp値はほぼすべて極小になるため、差の大きさは効果量で判断する。Recommended / Not Recommended の比較は Mann-Whitney 検定と順位双列相関 r、第1位感情の分布はカイ二乗検定とクラメールのV
  - プレイ時間は外れ値が極端なため Spearman の順位相関のみを使い、95%信頼区間は Fisher の z 変換で求める。Recommended かどうかがプレイ時間と感情の両方に関わるため、おすすめ別にも算出する
  - 同時に行う検定の p 値は Holm 法で補正する
  - ジャンル間の比較には Recommended 割合の差がそのまま表れるため、おすすめ別の平均を全体の Recommended 割合で重み付けし直した推薦率調整済み平均 (直接標準化) も出す。1レビューが複数ジャンルに属するため、ジャンル間の値は独立ではない
- 注4：ダッシュボード (`visualization/`)
  - `visualization/index.html` をブラウザで開くと表示できる。d3 と集計値をページに埋め込んだ1つのファイルなので、clone したあとデータの取得や集計をしなくても見られ、ネットワークも不要
  - 集計をやり直したら `90_prepare_visualization_data.py` を実行する。`data/visualization/` のCSVを作り、`page_shell.html` に d3・CSV・`dashboard.html` を埋め込んで `index.html` を作り直す。FPS 分析 (12) や妥当性確認 (15) の結果がなければ、そのグラフは省く
  - 感情モデルは悲しみ・怒り・嫌悪の区別が苦手なため、この3つは「否定的」としてまとめて示す
- 注5：`review_id` とトークン表 (`16_build_token_table.py`)
  - 元データにはレビューIDがなく、(appid, user, post_date) の組でも重複があるため、(appid, user, post_date, review) のSHA-1ハッシュの先頭16桁を `review_id` とする。同じ入力からは常に同じIDになり、完全に同じレビューは1件にまとめる
  - `review_id` は呼びにくいため、呼び名用の連番 `review_no` も付ける。FPS は `F00001`、FPS 以外の Action は `A000001` の形。行の順ではなく appid・投稿日・`review_id` の順に振るので、データを作り直しても同じ番号になる。データをつなぐときは `review_id` を使う
  - 形態素解析 (MeCab + unidic-lite) は1回だけ行い、全トークンを保存する。複合名詞や形容詞の否定などのまとめ方は、後続の分析でこの表から組み立てる
  - 研究の方針は [docs/research_plan.md](docs/research_plan.md) を参照
- 注6：特徴語分析 (`17_analyze_fps_keyness.py`)
  - 連続する普通名詞をつないだ複合名詞を、レビューごとに1回だけ数える。数詞など普通名詞以外の語で区切るため、「L4D」が「L」になるなど、数字を含む名前は分かれることがある
  - 語を含むレビュー数の2×2表 (FPS / FPS 以外の Action × 含む / 含まない) から、対数尤度比 G2 と log2 比 (各セルに0.5を足す) を求め、p 値は Holm 法で補正する
  - 多い側のグループで、出現レビュー数30件以上かつ出現タイトル数10作品以上の語だけを残す。さらに、その語を含むレビューの半分以上が同じ 1 作品のものである語も除く (研究計画 5.2)。感度分析として下限50件・100件も試す
  - 一部の人気タイトルに引っぱられていないかを見るため、タイトルごとの出現率をタイトル均等に平均した値と、各グループで最も多く出るタイトルの占有率も出す。均等平均ではレビュー10件未満のタイトルは除く
- 注7：再現性
  - まっさらな clone で 02・04〜08・12〜17・90 (当時は 11) を実行し直し、出力が今の結果と一致することを確かめた (2026-12-12)。20 と 21 も同じように確かめた (2026-12-28、21 は保存してある判定結果を使用)。01 (ダウンロード) と 03 (GPU での推論、約30分) は実行していない
  - 依存パッケージの版は `uv.lock` で固定している。Python は 3.12 (VPS) と 3.13 (korakuen、手元) が混在しているが、出力に差は出なかった
  - 03 の感情モデルは Hugging Face の版 (コミット) を固定して読み込む。GPU と CPU では、小数点以下の細かい桁が一致しないことがある
  - 02 は CSV をパスの順に読む。今のデータはこの修正の前に作ったもので、行の中身は同じだが行の順が違う。行の順は 03 以降に引き継がれるので、すべてを作り直すと、無作為に選ぶもの (14 の妥当性確認のサンプル、13・17 のレビュー例) が今と変わる
  - 90 の「入力長による1位の感情の一致率」のグラフは、`data/japanese_steam_reviews_emotions_maxlen512.csv` (長いレビューを区切る前の 03 の出力) がある場合だけ作られる。このファイルは `528a097` より前の 03 で作ったもので、今のスクリプトでは作れない

- 注8：カテゴリ判定は AI による仮の結果
  - 人の判定とまだ比べていないため、結論には使わない。確かめる手順と基準は [docs/category_validation.md](docs/category_validation.md) にある
  - 19 は同じ設定でも結果が完全には一致しない (お試しの 100 レビューで、判定がすべて一致した区間は 88.2%)。集計を再現するときは、保存してある `category_results/labels.jsonl` を使う
  - `labels.jsonl` はレビューの番号と、区間ごとのカテゴリ・肯否・要望だけを持ち、本文は含まない。判定の条件は `conditions.json` に記録している

## ゼミVPSのスペック

| 構成要素 | 詳細スペック |
| --- | --- |
| CPU | Intel Xeon Processor Sapphire Rapids |
| コア数とスレッド数 | 8コア 8スレッド、独立した8ソケット構成 |
| CPU拡張機能 | Intel AMX 対応 |
| アーキテクチャ | x86_64 |
| GPU | 物理GPU無し、QEMU Standard VGA 仮想グラフィック |
| RAM | 16GiB |
| ROM | 800GB |
| 仮想化環境 | QEMU KVM |
