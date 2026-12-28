"""集計した CSV から、結果を見るための HTML を 1 枚作る"""

import csv
import html
import json
import math
import re
from collections import Counter

BASE = "category_results"


def read(name):
    with open(f"{BASE}/{name}.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


overview = sorted(
    read("category_overview"), key=lambda r: -float(r["触れたレビュー(%)"])
)
number = {r["カテゴリ"]: r["番号"] for r in overview}


def label(name):
    return f'<th scope="row"><span class="no">{number[name]}</span>{html.escape(name)}</th>'


def topics():
    rows = []
    for r in overview:
        share = float(r["触れたレビュー(%)"])
        parts = "".join(
            f'<i class="{c}" style="flex-grow:{r[k]}" title="{k[:2]} {r[k]}%">'
            f"{round(float(r[k])) if float(r[k]) >= 9 else ''}</i>"
            for c, k in (("neg", "否定(%)"), ("neu", "中立(%)"), ("pos", "肯定(%)"))
            if float(r[k]) > 0
        )
        rows.append(
            f'<tr>{label(r["カテゴリ"])}<td class="num">{share:.1f}%</td>'
            f'<td><div class="bar"><i style="width:{share / 70 * 100:.1f}%"></i></div></td>'
            f'<td><div class="stack">{parts}</div></td>'
            f'<td class="num sub">{float(r["タイトル均等(%)"]):.1f}%</td></tr>'
        )
    return "".join(rows)


def forest(name, a, b, low, high, ticks, order):
    data = {}
    for r in read(name):
        category, polarity = r["カテゴリ/肯否"].rsplit("/", 1)
        data.setdefault(category, {})[polarity] = r

    def x(v):
        v = min(max(v, low), high)
        return math.log(v / low) / math.log(high / low) * 100

    grid = "".join(
        f'<b style="left:{x(t):.2f}%"{" class=one" if t == 1 else ""}></b>'
        for t in ticks
    )
    axis = "".join(f'<span style="left:{x(t):.2f}%">{t:g}</span>' for t in ticks)
    rows = []
    for category in sorted(data, key=lambda c: order(data[c])):
        lines = {"mark": "", "a": "", "b": "", "or": ""}
        for polarity, cls in (("否定", "neg"), ("肯定", "pos")):
            r = data[category][polarity]
            odds, lo, hi = (float(r[k]) for k in ("オッズ比", "95%CI下限", "95%CI上限"))
            sure = (
                float(r["p値 (Holm補正)"]) < 0.05
                and r["ほかの設定でも同じ向き"] == "True"
            )
            off = "" if sure else " off"
            tip = f"{polarity} {odds:.2f} (95%信頼区間 {lo:.2f}〜{hi:.2f})"
            lines["mark"] += (
                f'<div class="lane {cls}{off}" title="{tip}">{grid}'
                f'<u style="left:{x(lo):.2f}%;width:{x(hi) - x(lo):.2f}%"></u>'
                f'<i style="left:{x(odds):.2f}%"></i></div>'
            )
            lines["or"] += (
                f'<div class="v{off}"><span class="key {cls}{off}"></span>{polarity} {odds:.2f}</div>'
            )
            lines["a"] += f'<div class="v{off}">{float(r[a]):.1f}%</div>'
            lines["b"] += f'<div class="v{off}">{float(r[b]):.1f}%</div>'
        rows.append(
            f'<tr>{label(category)}<td class="plot">{lines["mark"]}</td><td class="num">{lines["or"]}</td>'
            f'<td class="num">{lines["a"]}</td><td class="num">{lines["b"]}</td></tr>'
        )
    return axis, "".join(rows)


def heat():
    rows = read("category_by_title")
    names = [
        r["カテゴリ"]
        for r in sorted(overview, key=lambda r: int(r["番号"]))
        if r["番号"] not in ("12", "14")
    ]
    head = "".join(
        f'<th scope="col"><span class="no">{number[n]}</span>{html.escape(n)}</th>'
        for n in names
    )
    out = []
    for polarity, cls, rgb in (
        ("否定", "neg", "200,50,10"),
        ("肯定", "pos", "42,120,214"),
    ):
        body = ""
        for r in rows:
            cells = ""
            for n in names:
                v = float(r[f"{n}/{polarity}"])
                alpha = min(v / 60, 1) * 0.6
                cells += f'<td style="background:rgba({rgb},{alpha:.2f})">{v:.0f}</td>'
            body += f'<tr><th scope="row">{html.escape(r["タイトル"])}</th><td class="n">{r["レビュー件数"]}</td>{cells}</tr>'
        out.append(
            f'<div class="scroll {cls}"><table class="heat"><thead><tr><th scope="col">タイトル</th>'
            f'<th scope="col" class="n">件数</th>{head}</tr></thead><tbody>{body}</tbody></table></div>'
        )
    return "".join(out)


def strongest(d):
    # 差がはっきりしたものを上に、その中では 1 から離れた順に並べる
    sizes = [
        abs(math.log(float(r["オッズ比"])))
        for r in d.values()
        if float(r["p値 (Holm補正)"]) < 0.05 and r["ほかの設定でも同じ向き"] == "True"
    ]
    return -max(sizes, default=0)


def reason_first(d):
    # 理由の分からない 12 と 13 は下に置く
    category = d["否定"]["カテゴリ/肯否"].rsplit("/", 1)[0]
    return number[category] in ("12", "13"), -float(d["否定"]["オッズ比"])


def tight(text):
    # 日本語と英数字の間の空白を詰める
    jp = "[ぁ-んァ-ヶー一-龠、。「」・]"
    text = re.sub(rf"(?<={jp}) (?=[0-9A-Za-z])", "", text)
    return re.sub(rf"(?<=[0-9A-Za-z]) (?={jp})", "", text)


def definitions():
    with open("docs/category_definitions.md", encoding="utf-8") as f:
        text = f.read()
    rows = []
    for block in re.split(r"^### ", text, flags=re.MULTILINE)[1:]:
        no, title = re.match(r"(\d+) (.+)", block).groups()
        item = {k: "" for k in ("定義", "含める", "例")}
        item.update(
            re.findall(
                r"^- (定義|含める|例): (.+)$",
                block.split("\n## ")[0],
                flags=re.MULTILINE,
            )
        )
        cells = "".join(
            f"<td>{html.escape(tight(v)) or '―'}</td>" for v in item.values()
        )
        rows.append(
            f'<tr><th scope="row"><span class="no">{no}</span><span>{html.escape(tight(title))}</span></th>{cells}</tr>'
        )
    return "".join(rows)


POLARITY = (("neg", "否定"), ("neu", "中立"), ("pos", "肯定"))
by_category, polarity_count = Counter(), Counter()
request_count, per_segment = Counter(), Counter()
with open(f"{BASE}/labels.jsonl", encoding="utf-8") as f:
    for line in f:
        for _, labels in json.loads(line)["labels"]:
            parsed = [x.split(":") for x in labels]
            for x in parsed:
                by_category[x[0], x[1]] += 1
                polarity_count[x[1]] += 1
            request_count["あり" if any(len(x) > 2 for x in parsed) else "なし"] += 1
            per_segment[min(len({x[0] for x in parsed}), 3)] += 1
label_total, segment_total = sum(polarity_count.values()), sum(per_segment.values())


def category_counts():
    names = {no: name for name, no in number.items()}
    total = {no: sum(by_category[no, p] for _, p in POLARITY) for no in names}
    longest = max(total.values())
    rows = []
    for no in sorted(names, key=int):
        parts = "".join(
            f'<i class="{c}" style="flex-grow:{by_category[no, p]}" title="{p} {by_category[no, p]:,}件"></i>'
            for c, p in POLARITY
            if by_category[no, p]
        )
        cells = "".join(
            f'<td class="num">{by_category[no, p]:,}</td>' for _, p in POLARITY
        )
        rows.append(
            f'<tr>{label(names[no])}<td><div class="stack" style="width:{total[no] / longest * 100:.1f}%">{parts}</div></td>'
            f'<td class="num"><strong>{total[no]:,}</strong></td><td class="num">{total[no] / label_total * 100:.1f}%</td>{cells}</tr>'
        )
    return "".join(rows)


def simple(title, unit, items):
    total = sum(v for _, v, _ in items)
    rows = "".join(
        f'<tr><th scope="row">{name}</th><td><div class="bar"><i class="{cls}" style="width:{v / total * 100:.1f}%"></i></div></td>'
        f'<td class="num">{v:,}</td><td class="num">{v / total * 100:.1f}%</td></tr>'
        for name, v, cls in items
    )
    return f'<div><h3>{title}</h3><p class="sub">{unit}</p><table>{rows}</table></div>'


small = "".join(
    (
        simple(
            "肯否",
            f"判定{label_total:,}件の内訳",
            [(p, polarity_count[p], c) for c, p in POLARITY],
        ),
        simple(
            "要望",
            f"{segment_total:,}区間の内訳",
            [(k, request_count[k], "") for k in ("あり", "なし")],
        ),
        simple(
            "1区間に付いたカテゴリの数",
            f"{segment_total:,}区間の内訳",
            [
                (n, per_segment[k], "")
                for k, n in ((1, "1つ"), (2, "2つ"), (3, "3つ以上"))
            ],
        ),
    )
)
print(
    "判定",
    label_total,
    "区間",
    segment_total,
    dict(polarity_count),
    dict(request_count),
    dict(per_segment),
)

rec_axis, rec_rows = forest(
    "category_recommend",
    "非推薦での割合(%)",
    "推薦での割合(%)",
    0.12,
    11,
    (0.2, 0.5, 1, 2, 5, 10),
    reason_first,
)
top_axis, top_rows = forest(
    "category_top20",
    "上位での割合(%)",
    "残りでの割合(%)",
    0.4,
    2.5,
    (0.5, 0.7, 1, 1.5, 2),
    strongest,
)

CSS = """
:root{--ink:#1b1b1b;--sub:#666;--line:#ddd;--neg:#c8320a;--pos:#2a78d6;--neu:#d4d4d4}
*{box-sizing:border-box}
body{margin:0;background:#fff;color:var(--ink);font:400 15px/1.75 "Zen Maru Gothic","Yu Gothic UI",sans-serif;word-break:auto-phrase}
main{max-width:1120px;margin:0 auto;padding:32px 24px 80px}
h2{font-size:24px;line-height:1.4;margin:72px 0 8px}
p{margin:0 0 12px;max-width:46em}
.note{border-block:1px solid var(--ink);padding:14px 0;max-width:none;margin:0}
.lead{font-size:17px}
.legend{display:flex;flex-wrap:wrap;gap:4px 24px;font-size:13px;margin:16px 0 4px}
.key{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;border:2px solid}
.key.neg{color:var(--neg);background:var(--neg)}.key.pos{color:var(--pos);background:var(--pos)}.key.neu{color:var(--neu);background:var(--neu)}
.key.off{background:#fff}
table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:7px 16px 7px 0;border-bottom:1px solid var(--line);vertical-align:middle}
thead th{font-size:13px;font-weight:500;color:var(--sub);border-color:var(--ink);line-height:1.45;vertical-align:bottom}
tbody th{font-weight:500;white-space:nowrap;width:210px}
.no{display:inline-block;width:1.9em;color:var(--sub);font-variant-numeric:tabular-nums}
.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;width:1%}
.sub{color:var(--sub)}
.bar{height:16px}.bar i{display:block;height:100%;background:#555;border-radius:0 3px 3px 0}
.stack{display:flex;gap:2px;height:22px;font-size:12px;line-height:22px}
.stack i{font-style:normal;text-align:center;flex-basis:0;min-width:2px;overflow:hidden}
.stack .neg{background:var(--neg);color:#fff}.stack .pos{background:var(--pos);color:#fff}.stack .neu{background:var(--neu)}
.plot{width:52%}
.lane,.v{height:22px;line-height:22px}
.lane{position:relative}
.lane b{position:absolute;top:0;bottom:0;width:1px;background:#eee}.lane b.one{background:#888}
.lane u{position:absolute;top:10px;height:2px}
.lane i{position:absolute;top:6px;width:10px;height:10px;margin-left:-5px;border-radius:50%;border:2px solid;box-shadow:0 0 0 2px #fff}
.lane.neg{color:var(--neg)}.lane.pos{color:var(--pos)}
.lane u,.lane i{background:currentColor}.lane.off i{background:#fff}.lane.off u{opacity:.45}
.v.off{color:#767676}
.v .key{vertical-align:-1px}
.axis{position:relative;height:20px;font-variant-numeric:tabular-nums}
.axis span{position:absolute;transform:translateX(-50%)}
.dir{display:flex;justify-content:space-between}
.tabs{display:flex;gap:24px;margin:16px 0 8px;border-bottom:1px solid var(--line)}
.tabs label{padding:6px 2px;cursor:pointer;border-bottom:3px solid transparent;margin-bottom:-1px;color:var(--sub)}
.tabs input{position:absolute;opacity:0}
.tabs label:has(:checked){color:var(--ink);font-weight:700;border-color:var(--ink)}
.tabs label:has(:focus-visible){outline:2px solid var(--ink);outline-offset:2px}
.heatbox:has(#hn:checked) .scroll.pos,.heatbox:has(#hp:checked) .scroll.neg{display:none}
.scroll{overflow:auto;max-height:78vh}
.heat{border-collapse:separate;border-spacing:0;font-size:13px;min-width:980px}
.heat td{text-align:center;padding:4px 2px;border:solid #fff;border-width:0 2px 2px 0;font-variant-numeric:tabular-nums}
.heat td.n,.heat th.n{text-align:right;padding-right:10px;color:var(--sub)}
.heat thead th{position:sticky;top:0;background:#fff;z-index:2;font-size:12px;width:6.6%;padding:4px 4px 6px 0;border-bottom:1px solid var(--ink)}
.heat thead .no{display:block}
.heat tbody th{position:sticky;left:0;background:#fff;z-index:1;width:230px;max-width:230px;overflow:hidden;text-overflow:ellipsis;padding:4px 12px 4px 0;border:0}
.heat thead th:first-child{left:0;z-index:3;width:230px}
h3{font-size:17px;margin:0}
.three{display:grid;grid-template-columns:repeat(3,1fr);gap:32px 48px;margin-top:40px}.three p{font-size:13px;margin:0 0 8px}
.three tbody th{width:4.6em}.three td:last-child{padding-right:0}
.bar i.neg{background:var(--neg)}.bar i.pos{background:var(--pos)}.bar i.neu{background:var(--neu)}
.defs td,.defs tbody th{vertical-align:top;font-size:14px;line-height:1.65;padding-block:10px}
.defs tbody th{white-space:normal;display:flex;width:auto;border:0}.defs tbody th .no{flex:none}
.defs tr{border-bottom:1px solid var(--line)}.defs td{border:0}
li{margin-bottom:6px}ul{padding-left:1.3em;max-width:48em}
@media screen and (max-width:760px){.three{grid-template-columns:1fr}main{padding-inline:16px}.wide{overflow-x:auto}.wide table{min-width:720px}tbody th{width:auto}.heat tbody th,.heat thead th:first-child{width:130px;max-width:130px}}@page{size:1200px 2600px;margin:36px 40px}
@media print{
body{-webkit-print-color-adjust:exact;print-color-adjust:exact}
main{max-width:none;padding:0}
h2{break-before:page;margin-top:0}.note+h2{break-before:auto;margin-top:24px}
h2::after{content:"AIによる仮の結果";float:right;font-size:13px;font-weight:400;color:var(--sub);line-height:34px}.note+h2::after{content:none}
.tabs{display:none}.scroll,.heatbox:has(#hn:checked) .scroll.pos,.heatbox:has(#hp:checked) .scroll.neg{display:block;overflow:visible;max-height:none}
.heatpage p{margin-bottom:20px}.scroll.pos{break-before:page}
.scroll::before{display:block;font-weight:700;margin-bottom:8px;content:"否定したレビューの割合"}.scroll.pos::before{content:"肯定したレビューの割合 (AIによる仮の結果)"}
.heat thead th,.heat tbody th{position:static}
tr{break-inside:avoid}
}
"""

LEGEND = (
    '<div class="legend"><span><span class="key neg"></span>否定</span><span><span class="key pos"></span>肯定</span>'
    '<span><span class="key off" style="color:#555"></span>白抜き: 差がはっきりしない</span><span>横線: 95%信頼区間</span></div>'
)


def forest_table(axis, rows, left, right, a, b):
    return (
        f'{LEGEND}<div class="wide"><table><thead><tr><th scope="col">カテゴリ</th>'
        f'<th scope="col"><div class="dir"><span>← {left}</span><span>{right} →</span></div><div class="axis">{axis}</div></th>'
        f'<th scope="col" class="num">オッズ比</th><th scope="col" class="num">{a}</th><th scope="col" class="num">{b}</th>'
        f"</tr></thead><tbody>{rows}</tbody></table></div>"
    )


page = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>カテゴリ判定の集計 (仮)</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Zen+Maru+Gothic:wght@400;500;700&display=swap">
<style>{CSS}</style></head><body><main>
<p class="note"><strong>AIによる仮の結果です。</strong>人の判定とまだ比べていないため、結論には使えません。対象はFPSの372タイトル、12,426レビュー (112,752区間) です</p>

<h2>カテゴリの区分</h2>
<p>1つの区間に、カテゴリ、肯否 (肯定・否定・中立)、要望 (あり・なし) を付けました。カテゴリは複数付くことがあります。15は欠番です</p>
<div class="wide"><table class="defs"><colgroup><col style="width:23%"><col style="width:22%"><col style="width:31%"><col></colgroup><thead><tr><th scope="col">カテゴリ</th><th scope="col">定義</th><th scope="col">含めるもの</th><th scope="col">例</th></tr></thead><tbody>{definitions()}</tbody></table></div>

<h2>判定の分布</h2>
<p>付いた判定{label_total:,}件をカテゴリごとに数えました。棒の長さが件数、色が肯否の内訳です</p>
<div class="legend"><span><span class="key neg"></span>否定</span><span><span class="key neu"></span>中立</span><span><span class="key pos"></span>肯定</span></div>
<div class="wide"><table><thead><tr><th scope="col">カテゴリ</th><th scope="col" style="width:46%"></th><th scope="col" class="num">件数</th><th scope="col" class="num">全体に<br>占める割合</th><th scope="col" class="num">否定</th><th scope="col" class="num">中立</th><th scope="col" class="num">肯定</th></tr></thead><tbody>{category_counts()}</tbody></table></div>
<div class="three">{small}</div>

<h2>話題の量と肯否</h2>
<p>ここからはレビュー単位で見ます。左の棒はその話題に触れたレビューの割合、右の帯は付いた判定の肯否の内訳 (%) です。いちばん右の列は、どのタイトルも同じ重みで数えた割合です。不具合とサーバーは否定に、爽快感は肯定に偏っています</p>
<div class="legend"><span><span class="key neg"></span>否定</span><span><span class="key neu"></span>中立</span><span><span class="key pos"></span>肯定</span></div>
<div class="wide"><table><thead><tr><th scope="col">カテゴリ</th><th scope="col" colspan="2">触れたレビュー</th><th scope="col" style="width:40%">肯否の内訳</th><th scope="col" class="num">タイトルを<br>均等にした割合</th></tr></thead><tbody>{topics()}</tbody></table></div>

<h2>推薦との結び付き</h2>
<p>推薦しないレビューと推薦するレビューを、同じタイトルの近い長さのものどうしで比べました。オッズ比が1より大きいほど、推薦しない人に多い話題です。推薦しない人には、運営と価格への不満が特に多く出ています。理由の分からない12と13は下に置いています</p>
{forest_table(rec_axis, rec_rows, "推薦する人に多い", "推薦しない人に多い", "推薦しない", "推薦する")}

<h2>長く遊んだ人の特徴</h2>
<p>50件以上のレビューがある50タイトルで、プレイ時間の上位20%と残りを同じように比べました。長く遊んだ人には、運営やほかのプレイヤーの話が多く出ています。運営の話は肯定も否定も多く、退屈さへの不満は少なめです</p>
{forest_table(top_axis, top_rows, "残りの人に多い", "上位20%に多い", "上位20%", "残り")}

<div class="heatpage"><h2>タイトルごとの違い</h2>
<p>その話題を否定、または肯定したレビューの割合 (%) です。色が濃いほど割合が高く、タイトルはレビューの多い順に並んでいます</p>
<div class="heatbox"><div class="tabs"><label><input type="radio" name="h" id="hn" checked>否定</label><label><input type="radio" name="h" id="hp">肯定</label></div>{heat()}</div></div>

<h2>読むときの注意</h2>
<ul>
<li>比較は結び付きを示すだけで、「不満が原因で推薦しなくなる」とまでは言えません</li>
<li>割合の列はタイトルや長さをそろえる前の値です。そのため、オッズ比と向きが合わないことがあります</li>
<li>「差がはっきりしない」としたのは、28項目分の補正をすると有意でないか、条件を変えると向きが変わる項目です</li>
<li>同じ100レビューを同じ設定で判定し直すと、区間の88.2%で判定がすべて一致しました。1割ほどは結果が変わります</li>
<li>12 (その他) と14 (ゴミ箱) は単独で付ける決まりですが、578区間 (0.5%) でほかのカテゴリと併用されていました。直さずに集計しています</li>
<li>11 (緊張感・爽快感)、12 (その他)、16 (ストーリー) は、お試しで別のAIとの一致が低かったカテゴリです</li>
<li>判定にはgemma4:26b-a4bを使いました</li>
</ul>
</main></body></html>"""

with open(f"{BASE}/category_report.html", "w", encoding="utf-8", newline="\n") as f:
    f.write(page)
