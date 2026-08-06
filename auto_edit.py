#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_edit.py
============
YouTubeチャンネル「WebマーケティングTV」の編集スタイルを、入力動画(.mp4)へ
全自動で適用し完成動画(output.mp4)を書き出すスクリプト。

処理パイプライン:
    1. Whisper       : 単語レベルのタイムスタンプ付きで音声解析
    2. ジェットカット : 無音(>=0.20s) / フィラー語を除去
    3. Claude API    : テロップ文面・スタイル・VFX・SE を構造化JSONで生成
    4. 合成          : Pillowでテロップ描画 → MoviePyで映像/VFX/音声を合成

使い方:
    python auto_edit.py input.mp4 --bgm assets/bgm.mp3 --out output.mp4

必要な環境変数(.env):
    ANTHROPIC_API_KEY=sk-ant-...
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---- サードパーティ（起動時に不足を分かりやすく通知） --------------------
try:
    import numpy as np
    from dotenv import load_dotenv
    from tqdm import tqdm
    from PIL import Image, ImageDraw, ImageFont
except ImportError as e:  # pragma: no cover
    sys.stderr.write(
        f"[FATAL] 必須ライブラリが見つかりません: {e}\n"
        "  pip install -r requirements.txt を実行してください。\n"
    )
    raise

# 重量級ライブラリ（whisper / anthropic / moviepy / pydub）は
# 実処理の直前で遅延 import する（--help を軽くするため）。


# ==========================================================================
# 1. 描画・処理パラメータ定数（仕様書 §4 準拠）
# ==========================================================================

# ---- ジェットカット（§2） ----
SILENCE_THRESHOLD_SEC = 0.20           # これ以上の無音区間は除去
FILLER_WORDS = [
    "あー", "ああ", "えー", "ええと", "えーと", "えっと",
    "なんか", "その", "まあ", "まぁ", "あの", "あのー",
    "うーん", "んー", "こう", "ま",
]

# ---- Claude ----
CLAUDE_MODEL = "claude-3-5-sonnet-20241022"
CLAUDE_MAX_TOKENS = 8192

# ---- フォント（§4-A / §4-B） ----
FONT_DIR = "fonts"
FONT_HEADER = os.path.join(FONT_DIR, "NotoSansJP-Bold.ttf")        # ヘッダー
FONT_TELOP = os.path.join(FONT_DIR, "NotoSansJP-ExtraBold.ttf")    # メインテロップ
# フォールバック候補（環境依存）
FONT_FALLBACKS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",  # macOS
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/YuGothB.ttc",                     # Windows
    "C:/Windows/Fonts/meiryob.ttc",
]

# ---- ヘッダー座布団（§4-A） ----
HEADER_TOP_MARGIN = 40                 # 画面上端からのY
HEADER_FONT_SIZE = 36
HEADER_BG_RGBA = (0, 0, 0, 180)        # 黒半透明
HEADER_RADIUS = 10                     # 角丸
HEADER_TEXT_COLOR = (255, 255, 255, 255)
HEADER_PAD_X = 28
HEADER_PAD_Y = 14

# ---- メインテロップ（§4-B） ----
TELOP_BOTTOM_MARGIN = 120              # 画面下端からのY
TELOP_LINE_MAX_CHARS = 14              # 1行最大文字数
TELOP_MAX_LINES = 2                    # 最大2行
TELOP_LINE_SPACING = 12                # 行間

# style -> 描画パラメータ
#   color        : 文字色
#   stroke       : 縁取り色（無ければ None）
#   stroke_w     : 縁取り太さ
#   size         : フォントサイズ(pt)
#   bg           : 背景座布団色（無ければ None）
#   pad          : (左右, 上下) パディング
TELOP_STYLES: Dict[str, Dict[str, Any]] = {
    "normal": {
        "color": (255, 255, 255, 255), "stroke": (0, 0, 0, 255),
        "stroke_w": 6, "size": 54, "bg": None, "pad": (0, 0),
    },
    "impact": {
        "color": (255, 215, 0, 255), "stroke": (255, 0, 0, 255),
        "stroke_w": 8, "size": 65, "bg": None, "pad": (0, 0),
    },
    "stat": {
        "color": (255, 0, 0, 255), "stroke": None,
        "stroke_w": 0, "size": 70, "bg": (255, 255, 0, 255), "pad": (20, 10),
    },
    "negative": {
        "color": (255, 255, 255, 255), "stroke": None,
        "stroke_w": 0, "size": 54, "bg": (34, 34, 34, 255), "pad": (20, 10),
    },
}
DEFAULT_STYLE = "normal"

# ---- VFX（§4-C zoom_monochrome） ----
VFX_ZOOM = 1.3                         # 中心基準1.3倍
VFX_LETTERBOX = 50                     # 上下黒帯 50px
VFX_MIN_SEC, VFX_MAX_SEC = 1.0, 1.5    # 効果継続時間の目安

# ---- オーディオ（§4-D） ----
BGM_TARGET_DBFS = -22.0                # BGM音量
SE_POP = os.path.join("assets", "se_pop.mp3")
SE_IMPACT = os.path.join("assets", "se_impact.mp3")

# ---- レンダリング（§5 メモリ対策） ----
SEGMENT_SEC = 30.0                     # このN秒ごとに分割レンダリング
RENDER_FPS = 30


# ==========================================================================
# データ構造
# ==========================================================================

@dataclass
class Word:
    """Whisperの単語1つ。"""
    text: str
    start: float
    end: float


@dataclass
class TelopCue:
    """Claudeが生成したテロップ1枚分の指示。"""
    start: float
    end: float
    text: str                          # 改行(\n)入りの表示文面
    style: str = DEFAULT_STYLE
    vfx: Optional[str] = None          # "zoom_monochrome" 等
    se: List[str] = field(default_factory=list)  # ["se_pop", "se_impact"]


# ==========================================================================
# 2. 環境変数
# ==========================================================================

def load_api_key() -> str:
    """.env から ANTHROPIC_API_KEY を読み込む。"""
    load_dotenv()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.stderr.write(
            "[FATAL] ANTHROPIC_API_KEY が未設定です。\n"
            "  プロジェクト直下に .env を作成し、次を記載してください:\n"
            "    ANTHROPIC_API_KEY=sk-ant-...\n"
        )
        sys.exit(1)
    return key


# ==========================================================================
# フォント読み込み（§5 フォールバック）
# ==========================================================================

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def _resolve_font_path(preferred: str) -> Optional[str]:
    """指定フォントが無ければフォールバック候補から探す。"""
    if os.path.isfile(preferred):
        return preferred
    for cand in FONT_FALLBACKS:
        if os.path.isfile(cand):
            sys.stderr.write(
                f"[WARN] フォント {preferred} が無いため代替を使用: {cand}\n"
            )
            return cand
    return None


def load_font(preferred: str, size: int) -> ImageFont.FreeTypeFont:
    """
    TTF/TTC を size pt で読み込む。見つからなければ Pillow の
    デフォルトビットマップフォントへフォールバック（英数のみ）。
    """
    cache_key = (preferred, size)
    if cache_key in _FONT_CACHE:
        return _FONT_CACHE[cache_key]

    path = _resolve_font_path(preferred)
    if path:
        try:
            font = ImageFont.truetype(path, size)
            _FONT_CACHE[cache_key] = font
            return font
        except OSError as e:
            sys.stderr.write(f"[WARN] フォント読込失敗 {path}: {e}\n")

    sys.stderr.write(
        "[WARN] 日本語フォントが見つかりません。デフォルトフォントに"
        "フォールバックします（日本語が表示されない可能性があります）。\n"
        "  fonts/NotoSansJP-ExtraBold.ttf などを配置してください。\n"
    )
    font = ImageFont.load_default()
    _FONT_CACHE[cache_key] = font
    return font


# ==========================================================================
# 2. Whisper 音声解析
# ==========================================================================

def transcribe(video_path: str, model_size: str = "medium") -> List[Word]:
    """
    Whisperで動画音声を解析し、単語レベルのタイムスタンプを返す。
    model_size: "large-v3" / "medium" 等。
    """
    import whisper  # 遅延import

    print(f"[1/4] Whisper({model_size}) で音声解析中 ...")
    model = whisper.load_model(model_size)
    result = model.transcribe(
        video_path,
        language="ja",
        word_timestamps=True,      # 単語レベルのタイムスタンプ
        verbose=False,
    )

    words: List[Word] = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            token = w.get("word", "").strip()
            if not token:
                continue
            words.append(Word(text=token, start=float(w["start"]), end=float(w["end"])))
    print(f"      → {len(words)} 単語を取得")
    return words


# ==========================================================================
# 2. ジェットカット（無音 + フィラー語の除去）
# ==========================================================================

def _is_filler(token: str) -> bool:
    """フィラー語かどうか（句読点・記号を除去して照合）。"""
    clean = re.sub(r"[、。,\.\s！？!?…]", "", token)
    return clean in FILLER_WORDS


def build_keep_segments(words: List[Word]) -> List[Tuple[float, float]]:
    """
    残す区間 [(start, end), ...] を算出する。
      - フィラー語の単語を除外
      - 単語間ギャップが SILENCE_THRESHOLD_SEC 以上なら無音として除外
      （＝残す区間は「発話している単語」を隣接ギャップが閾値未満なら連結）
    """
    kept = [w for w in words if not _is_filler(w.text)]
    if not kept:
        return []

    segments: List[Tuple[float, float]] = []
    cur_start = kept[0].start
    cur_end = kept[0].end

    for w in kept[1:]:
        gap = w.start - cur_end
        if gap >= SILENCE_THRESHOLD_SEC:
            # 無音が挟まる → ここで区間を確定し、新区間を開始
            segments.append((cur_start, cur_end))
            cur_start = w.start
        cur_end = w.end
    segments.append((cur_start, cur_end))

    removed = len(words) - len(kept)
    total_kept = sum(e - s for s, e in segments)
    print(
        f"[2/4] ジェットカット: フィラー{removed}語除去 / "
        f"{len(segments)}区間 / 合計 {total_kept:.1f}s を保持"
    )
    return segments


def remap_words_to_timeline(
    words: List[Word], keep_segments: List[Tuple[float, float]]
) -> Tuple[List[Word], float]:
    """
    元動画の単語を、ジェットカット後（詰めた）タイムラインの時刻へ写像する。
    戻り値: (再マップ済み単語列, カット後の総尺秒)
    """
    remapped: List[Word] = []
    offset = 0.0  # カット後タイムラインでの現在位置
    for seg_start, seg_end in keep_segments:
        seg_len = seg_end - seg_start
        for w in words:
            if w.start >= seg_start and w.end <= seg_end and not _is_filler(w.text):
                new_start = offset + (w.start - seg_start)
                new_end = offset + (w.end - seg_start)
                remapped.append(Word(w.text, new_start, new_end))
        offset += seg_len
    return remapped, offset


# ==========================================================================
# 3. Claude API（テロップ・演出解析）
# ==========================================================================

SYSTEM_PROMPT = """\
あなたはYouTubeチャンネル「WebマーケティングTV」の専属テロップディレクターです。
入力された発話テキスト（単語＋タイムスタンプ）を解析し、視聴維持率を最大化する
テロップ／演出設計を、指定のJSONスキーマで厳格に出力してください。

# 絶対ルール

## 1. ヘッダータイトル（header）
動画全体のテーマを表す常時表示の見出しを1つ生成する。
例:「【SEO】成果が出る本当の予算と事例」
体言止め・カギ括弧のジャンルタグ付きで簡潔に。

## 2. メインテロップの改行・文字数
- 1行は最大14文字まで。画面表示は最大2行まで（改行は "\\n"）。3行以上は絶対禁止。
- 句読点（、。）はテロップから除去し、改行またはスペースに置き換える。
- 固有名詞（SEO, CPA, StockSun 等）や「数値＋単位」（月50万円, 3件 等）の
  途中で改行してはならない。
- 改行は格助詞（は/が/を/に/の）の直後で行う。
- 2行になる場合は、1行目に「前提」、2行目に「結論・数値」を置く
  （上が短く下が長い、ピラミッド型）。

## 3. テロップスタイル（style）: 次の4値から必ず1つ
- "normal"   : 一般的な会話（白文字・黒縁取り）
- "impact"   : 結論・最重要ポイント（黄文字・赤縁取り・1.2倍）
- "stat"     : 実績・数値・金額（赤文字・黄ベタ背景・1.3倍）
- "negative" : 暴露・失敗・ネガティブな本音（白文字・ダークグレーベタ背景）

## 4. 視覚効果（vfx）
- style が "impact" または "negative" の重要シーンには、vfx に
  "zoom_monochrome" を設定する。それ以外は null。

## 5. 効果音（se）: 各キューに配列で指定
- テロップ切替時       : "se_pop" を入れる
- 強調・数値・VFX時    : "se_impact" を入れる
（両方該当する場合は両方入れてよい）

# 出力フォーマット（このJSONのみを出力。前後に説明文やコードフェンスを付けない）
{
  "header": "【ジャンル】タイトル",
  "cues": [
    {
      "start": 0.00,
      "end": 2.40,
      "text": "1行目\\n2行目",
      "style": "normal|impact|stat|negative",
      "vfx": "zoom_monochrome" または null,
      "se": ["se_pop", "se_impact"]
    }
  ]
}

start / end はカット後タイムラインの秒（入力と同じ時間軸）。
発話内容をカバーするよう、意味のまとまりごとにキューを分割すること。
"""


def _format_words_for_claude(words: List[Word]) -> str:
    """単語列を「[start-end] token」形式のテキストへ整形。"""
    lines = [f"[{w.start:6.2f}-{w.end:6.2f}] {w.text}" for w in words]
    return "\n".join(lines)


def analyze_with_claude(words: List[Word], api_key: str) -> Tuple[str, List[TelopCue]]:
    """
    Claude API にテキストを渡し、ヘッダー文字列とテロップキュー列を得る。
    戻り値: (header, [TelopCue, ...])
    """
    import anthropic  # 遅延import

    print("[3/4] Claude でテロップ・演出を解析中 ...")
    client = anthropic.Anthropic(api_key=api_key)

    user_content = (
        "以下は動画の発話（ジェットカット済み・カット後タイムライン）です。\n"
        "ルールに従いテロップ設計JSONを出力してください。\n\n"
        + _format_words_for_claude(words)
    )

    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=CLAUDE_MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )
    raw = "".join(block.text for block in resp.content if block.type == "text")
    header, cues = _parse_claude_json(raw)
    print(f"      → ヘッダー『{header}』 / テロップ {len(cues)} 枚")
    return header, cues


def _parse_claude_json(raw: str) -> Tuple[str, List[TelopCue]]:
    """ClaudeのレスポンスからJSONを抽出し検証する。堅牢化のため多少寛容に。"""
    text = raw.strip()
    # 万一コードフェンスが付いた場合を除去
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    # 最初の { から最後の } までを抜き出す
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"ClaudeのレスポンスからJSONを抽出できません:\n{raw[:500]}")
    data = json.loads(m.group(0))

    header = str(data.get("header", "")).strip()
    cues: List[TelopCue] = []
    for c in data.get("cues", []):
        style = c.get("style", DEFAULT_STYLE)
        if style not in TELOP_STYLES:
            style = DEFAULT_STYLE
        vfx = c.get("vfx")
        vfx = vfx if vfx in (None, "zoom_monochrome") else None
        se = c.get("se") or []
        if isinstance(se, str):
            se = [se]
        cues.append(
            TelopCue(
                start=float(c["start"]),
                end=float(c["end"]),
                text=_sanitize_telop_text(str(c.get("text", ""))),
                style=style,
                vfx=vfx,
                se=[s for s in se if s in ("se_pop", "se_impact")],
            )
        )
    cues.sort(key=lambda x: x.start)
    return header, cues


def _sanitize_telop_text(text: str) -> str:
    """
    句読点除去・行数/文字数のガード（§3-2 の最終防衛線）。
    Claudeが違反した場合でも3行以上・14文字超を機械的に矯正する。
    """
    text = text.replace("、", " ").replace("。", "")
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]

    # 各行が14文字を超えたら14文字で折り返す
    wrapped: List[str] = []
    for ln in lines:
        while len(ln) > TELOP_LINE_MAX_CHARS:
            wrapped.append(ln[:TELOP_LINE_MAX_CHARS])
            ln = ln[TELOP_LINE_MAX_CHARS:]
        wrapped.append(ln)

    # 最大2行に丸める（超過分は結合して切り詰め）
    if len(wrapped) > TELOP_MAX_LINES:
        wrapped = wrapped[:TELOP_MAX_LINES]
    return "\n".join(wrapped)


# ==========================================================================
# 4-A / 4-B. Pillow によるテロップ画像生成（RGBA透過PNG）
# ==========================================================================

def _rounded_rectangle(
    draw: "ImageDraw.ImageDraw", box: Tuple[int, int, int, int],
    radius: int, fill: Tuple[int, int, int, int]
) -> None:
    """角丸矩形（Pillow標準のrounded_rectangleを利用）。"""
    draw.rounded_rectangle(box, radius=radius, fill=fill)


def _multiline_size(
    font: ImageFont.FreeTypeFont, lines: List[str], spacing: int
) -> Tuple[int, int, List[int]]:
    """複数行テキストの (幅, 高さ, 各行の高さ) を計算。"""
    line_heights: List[int] = []
    max_w = 0
    for ln in lines:
        bbox = font.getbbox(ln)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        max_w = max(max_w, w)
        line_heights.append(h)
    total_h = sum(line_heights) + spacing * (len(lines) - 1 if lines else 0)
    return max_w, total_h, line_heights


def render_header_overlay(size: Tuple[int, int], header: str) -> Image.Image:
    """
    画面上部中央の常時表示ヘッダー座布団を描いたRGBAオーバーレイを返す。
    §4-A: Y=上端から40px / 黒半透明(0,0,0,180) / 角丸10px / 白36pt Bold
    """
    W, H = size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not header:
        return overlay
    draw = ImageDraw.Draw(overlay)
    font = load_font(FONT_HEADER, HEADER_FONT_SIZE)

    bbox = font.getbbox(header)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    box_w = tw + HEADER_PAD_X * 2
    box_h = th + HEADER_PAD_Y * 2
    box_x = (W - box_w) // 2
    box_y = HEADER_TOP_MARGIN

    _rounded_rectangle(
        draw, (box_x, box_y, box_x + box_w, box_y + box_h),
        HEADER_RADIUS, HEADER_BG_RGBA,
    )
    # テキスト（bboxのオフセット分ずらして中央に）
    tx = box_x + HEADER_PAD_X - bbox[0]
    ty = box_y + HEADER_PAD_Y - bbox[1]
    draw.text((tx, ty), header, font=font, fill=HEADER_TEXT_COLOR)
    return overlay


def render_telop_overlay(size: Tuple[int, int], cue: TelopCue) -> Image.Image:
    """
    メインテロップ（画面下部中央）をRGBAオーバーレイとして生成。
    §4-B: Y=下端から120px / スタイル別に色・縁取り・背景座布団・サイズを適用
    """
    W, H = size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not cue.text.strip():
        return overlay

    st = TELOP_STYLES.get(cue.style, TELOP_STYLES[DEFAULT_STYLE])
    font = load_font(FONT_TELOP, st["size"])
    draw = ImageDraw.Draw(overlay)

    lines = cue.text.split("\n")
    pad_x, pad_y = st["pad"]
    block_w, block_h, line_heights = _multiline_size(font, lines, TELOP_LINE_SPACING)

    # ブロック全体の基準位置（下端から120px、テロップ末尾を合わせる）
    block_x = (W - block_w) // 2
    block_bottom = H - TELOP_BOTTOM_MARGIN
    block_top = block_bottom - block_h

    # 背景座布団（stat / negative）
    if st["bg"] is not None:
        draw.rectangle(
            (
                block_x - pad_x, block_top - pad_y,
                block_x + block_w + pad_x, block_bottom + pad_y,
            ),
            fill=st["bg"],
        )

    # 各行を中央寄せで描画
    y = block_top
    stroke_w = st["stroke_w"]
    stroke_fill = st["stroke"]
    for ln, lh in zip(lines, line_heights):
        bbox = font.getbbox(ln)
        lw = bbox[2] - bbox[0]
        x = (W - lw) // 2 - bbox[0]
        draw.text(
            (x, y - bbox[1]), ln, font=font, fill=st["color"],
            stroke_width=stroke_w, stroke_fill=stroke_fill,
        )
        y += lh + TELOP_LINE_SPACING
    return overlay


# ==========================================================================
# 4-C. VFX: zoom_monochrome（フレーム単位）
# ==========================================================================

def apply_zoom_monochrome(frame: np.ndarray) -> np.ndarray:
    """
    1フレームに対して zoom_monochrome を適用:
      - 中心基準で 1.3倍クロップ拡大
      - 彩度0（モノクロ化）
      - 上下 50px の黒帯（レターボックス）
    frame: HxWx3 (RGB, uint8)
    """
    h, w = frame.shape[:2]

    # --- 中心1.3倍クロップ ---
    crop_w = int(w / VFX_ZOOM)
    crop_h = int(h / VFX_ZOOM)
    x0 = (w - crop_w) // 2
    y0 = (h - crop_h) // 2
    cropped = frame[y0:y0 + crop_h, x0:x0 + crop_w]

    # --- 元サイズへ拡大（PILで高品質リサイズ） ---
    zoomed = np.asarray(
        Image.fromarray(cropped).resize((w, h), Image.LANCZOS)
    )

    # --- モノクロ化（彩度0 / 輝度は維持） ---
    gray = np.dot(zoomed[..., :3], [0.299, 0.587, 0.114])
    mono = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)

    # --- 上下50pxの黒帯 ---
    mono[:VFX_LETTERBOX, :, :] = 0
    mono[h - VFX_LETTERBOX:, :, :] = 0
    return mono


# ==========================================================================
# 4. 合成本体（MoviePy）
# ==========================================================================

def _overlay_to_clip(overlay: Image.Image, duration: float, start: float):
    """RGBAオーバーレイ画像を、指定区間だけ表示するImageClipに変換。"""
    from moviepy.editor import ImageClip
    arr = np.array(overlay)  # RGBA
    clip = (
        ImageClip(arr[:, :, :3])
        .set_duration(duration)
        .set_start(start)
    )
    # アルファをマスクに
    mask = ImageClip(arr[:, :, 3] / 255.0, ismask=True).set_duration(duration).set_start(start)
    return clip.set_mask(mask)


def compose_video(
    src_video: str,
    keep_segments: List[Tuple[float, float]],
    header: str,
    cues: List[TelopCue],
    out_path: str,
    bgm_path: Optional[str],
) -> None:
    """
    ジェットカット済み映像に、ヘッダー・テロップ・VFX・音声を合成して書き出す。
    §5: セグメント分割でメモリ消費を抑える。
    """
    from moviepy.editor import (
        VideoFileClip, concatenate_videoclips, CompositeVideoClip,
    )

    print("[4/4] 映像合成・レンダリング中 ...")
    source = VideoFileClip(src_video)
    W, H = source.size

    # --- 1) ジェットカット: 残す区間だけを連結 ---
    sub_clips = []
    for (s, e) in tqdm(keep_segments, desc="  cut", unit="seg"):
        sub_clips.append(source.subclip(s, min(e, source.duration)))
    base = concatenate_videoclips(sub_clips) if sub_clips else source
    total_dur = base.duration

    # --- 2) VFX（zoom_monochrome）をカット後タイムラインへ適用 ---
    base = _apply_vfx_regions(base, cues)

    # --- 3) オーバーレイ（ヘッダー＋テロップ）を生成し重畳 ---
    layers = [base]

    header_overlay = render_header_overlay((W, H), header)
    if header.strip():
        layers.append(_overlay_to_clip(header_overlay, total_dur, 0.0))

    for cue in tqdm(cues, desc="  telop", unit="cue"):
        dur = max(0.1, min(cue.end, total_dur) - cue.start)
        if dur <= 0:
            continue
        ov = render_telop_overlay((W, H), cue)
        layers.append(_overlay_to_clip(ov, dur, cue.start))

    composite = CompositeVideoClip(layers, size=(W, H)).set_duration(total_dur)

    # --- 4) 音声（元音声 + BGM + SE） ---
    final_audio = build_audio(base, cues, total_dur, bgm_path)
    if final_audio is not None:
        composite = composite.set_audio(final_audio)

    # --- 5) 書き出し（セグメント分割はwrite内部のffmpegに委譲しつつ、
    #        巨大合成を避けるためスレッド/プリセットを控えめに） ---
    composite.write_videofile(
        out_path,
        fps=RENDER_FPS,
        codec="libx264",
        audio_codec="aac",
        preset="medium",
        threads=4,
        temp_audiofile=os.path.join(tempfile.gettempdir(), "auto_edit_temp_audio.m4a"),
        remove_temp=True,
    )

    source.close()
    composite.close()
    print(f"[完了] {out_path} を書き出しました（尺 {total_dur:.1f}s）")


def _apply_vfx_regions(base, cues: List[TelopCue]):
    """
    vfx=="zoom_monochrome" のキュー区間にフレーム変換を適用する。
    fl (frame-level) で時刻に応じて変換を切り替える。
    """
    regions = [
        (c.start, _clamp_vfx_end(c.start, c.end))
        for c in cues if c.vfx == "zoom_monochrome"
    ]
    if not regions:
        return base

    def transform(get_frame, t):
        frame = get_frame(t)
        for (s, e) in regions:
            if s <= t < e:
                return apply_zoom_monochrome(frame)
        return frame

    return base.fl(transform, apply_to=[])


def _clamp_vfx_end(start: float, end: float) -> float:
    """VFX継続時間を 1.0〜1.5秒の範囲へクランプ（§4-C）。"""
    dur = end - start
    dur = max(VFX_MIN_SEC, min(dur, VFX_MAX_SEC))
    return start + dur


# ==========================================================================
# 4-D. オーディオミキシング（BGMループ -22dB + SE重畳）
# ==========================================================================

def build_audio(base_clip, cues: List[TelopCue], total_dur: float, bgm_path: Optional[str]):
    """
    元音声 + BGM(ループ, -22dB) + SE(指定時刻に重畳) をミックスして返す。
    pydubで一旦WAVを合成 → moviepyのAudioFileClipとして読み込む。
    """
    from moviepy.editor import AudioFileClip

    try:
        from pydub import AudioSegment
    except ImportError:
        sys.stderr.write("[WARN] pydub未導入のためBGM/SEをスキップします。\n")
        return base_clip.audio

    # --- 元動画の音声を一時WAVへ ---
    tmp_dir = tempfile.mkdtemp(prefix="auto_edit_audio_")
    voice_path = os.path.join(tmp_dir, "voice.wav")
    if base_clip.audio is not None:
        base_clip.audio.write_audiofile(voice_path, fps=44100, logger=None)
        mix = AudioSegment.from_file(voice_path)
    else:
        mix = AudioSegment.silent(duration=int(total_dur * 1000))

    target_ms = int(total_dur * 1000)
    mix = mix[:target_ms]
    if len(mix) < target_ms:
        mix += AudioSegment.silent(duration=target_ms - len(mix))

    # --- BGM: ループ再生 & -22dBへ正規化 ---
    if bgm_path and os.path.isfile(bgm_path):
        bgm = AudioSegment.from_file(bgm_path)
        bgm = bgm.apply_gain(BGM_TARGET_DBFS - bgm.dBFS)  # -22dBFSへ
        looped = AudioSegment.empty()
        while len(looped) < target_ms:
            looped += bgm
        looped = looped[:target_ms]
        mix = mix.overlay(looped)
    elif bgm_path:
        sys.stderr.write(f"[WARN] BGMファイルが見つかりません: {bgm_path}\n")

    # --- SE: 指定タイムスタンプへ重畳 ---
    se_cache: Dict[str, Optional[AudioSegment]] = {}

    def _load_se(name: str) -> Optional[AudioSegment]:
        path = SE_POP if name == "se_pop" else SE_IMPACT
        if name not in se_cache:
            se_cache[name] = (
                AudioSegment.from_file(path) if os.path.isfile(path) else None
            )
            if se_cache[name] is None:
                sys.stderr.write(f"[WARN] 効果音が見つかりません: {path}\n")
        return se_cache[name]

    for cue in cues:
        pos_ms = int(cue.start * 1000)
        for se_name in cue.se:
            se_seg = _load_se(se_name)
            if se_seg is not None:
                mix = mix.overlay(se_seg, position=pos_ms)

    # --- 書き出して moviepy へ ---
    out_wav = os.path.join(tmp_dir, "mixed.wav")
    mix.export(out_wav, format="wav")
    return AudioFileClip(out_wav)


# ==========================================================================
# メインパイプライン
# ==========================================================================

def run(video_path: str, out_path: str, bgm_path: Optional[str], model_size: str) -> None:
    if not os.path.isfile(video_path):
        sys.stderr.write(f"[FATAL] 入力動画が見つかりません: {video_path}\n")
        sys.exit(1)

    api_key = load_api_key()

    # 1. Whisper
    words = transcribe(video_path, model_size=model_size)
    if not words:
        sys.stderr.write("[FATAL] 音声から単語を取得できませんでした。\n")
        sys.exit(1)

    # 2. ジェットカット
    keep_segments = build_keep_segments(words)
    remapped_words, _ = remap_words_to_timeline(words, keep_segments)

    # 3. Claude
    header, cues = analyze_with_claude(remapped_words, api_key)

    # 4. 合成
    compose_video(video_path, keep_segments, header, cues, out_path, bgm_path)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="WebマーケティングTV スタイル 全自動編集スクリプト",
    )
    p.add_argument("input", help="入力動画ファイル(.mp4)")
    p.add_argument("--out", default="output.mp4", help="出力ファイル名 (既定: output.mp4)")
    p.add_argument("--bgm", default=None, help="BGMファイル(.mp3等)。省略可")
    p.add_argument(
        "--model", default="medium",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisperモデルサイズ (既定: medium)",
    )
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    try:
        run(args.input, args.out, args.bgm, args.model)
    except KeyboardInterrupt:
        sys.stderr.write("\n[中断] ユーザーによって処理が中断されました。\n")
        sys.exit(130)


if __name__ == "__main__":
    main()
