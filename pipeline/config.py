#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/config.py
==================
自動編集パイプライン全体の設定を1か所に集約するモジュール。

思想（最重要）:
  ここに並ぶ「秒数」や「しきい値」は *機械的なカット規則ではない*。
  無音・フィラーの一次候補を抽出するための下準備でしかなく、
  最終的な CUT / KEEP・テロップ化の可否・改行・演出は
  すべて `llm_director` が文脈判断で決定する（絶対制約事項 §1）。

  つまり定数は「編集判断を支える知識」であって「従うべきルール」ではない。
"""

from __future__ import annotations

import os
import shutil
from typing import Dict, List, Optional

# ==========================================================================
# パス
# ==========================================================================

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE_DIR = os.path.join(ROOT_DIR, "pipeline")
PROMPTS_DIR = os.path.join(PIPELINE_DIR, "prompts")
KNOWLEDGE_DIR = os.path.join(PIPELINE_DIR, "knowledge")
FONT_DIR = os.path.join(ROOT_DIR, "fonts")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
INPUT_DIR = os.path.join(ROOT_DIR, "input")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")

DEFAULT_INPUT = os.path.join(INPUT_DIR, "source.mp4")
DEFAULT_OUTPUT = os.path.join(OUTPUT_DIR, "final.mp4")
DEFAULT_EDIT_PLAN = os.path.join(OUTPUT_DIR, "edit_plan.json")


# ==========================================================================
# FFmpeg バイナリ解決
#   1) 環境変数 FFMPEG_BINARY
#   2) PATH 上の ffmpeg
#   3) Playwright 同梱 ffmpeg (/opt/pw-browsers/ffmpeg-*/ffmpeg-linux)
#   4) imageio-ffmpeg 同梱バイナリ
# ==========================================================================

def _discover_ffmpeg() -> Optional[str]:
    env = os.environ.get("FFMPEG_BINARY")
    if env and os.path.isfile(env):
        return env

    which = shutil.which("ffmpeg")
    if which:
        return which

    # Playwright 同梱（このリポジトリの実行環境に存在することがある）
    pw_root = "/opt/pw-browsers"
    if os.path.isdir(pw_root):
        for name in sorted(os.listdir(pw_root)):
            if name.startswith("ffmpeg"):
                for cand in ("ffmpeg-linux", "ffmpeg", "ffmpeg.exe"):
                    p = os.path.join(pw_root, name, cand)
                    if os.path.isfile(p):
                        return p

    # imageio-ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


FFMPEG_BINARY = _discover_ffmpeg()
FFPROBE_BINARY = shutil.which("ffprobe")  # 無ければ ffmpeg で代替する


# ==========================================================================
# LLM（Decision Engine）
# ==========================================================================

# 仕様書は claude-3-5-sonnet を推奨しているが、当該IDは 2025-10 に提供終了
# （retired）となっている。ここでは現行の高性能モデルを既定にする。
#   - CLAUDE_MODEL_DIRECTOR : 文脈判断（微妙なCUT/KEEP・テロップ選択）を担う本命
#     編集者の「感覚」を再現する中核なので能力重視で claude-opus-5 を既定に。
#   - コスト最適化したい場合は "claude-sonnet-5" に差し替え可（1本置換で済む）。
CLAUDE_MODEL_DIRECTOR = os.environ.get("CLAUDE_MODEL", "claude-opus-5")
CLAUDE_MAX_TOKENS = 16000

# 1回のLLM呼び出しに載せる発話の目安（トークン過多と精度低下を防ぐための窓）。
# ※ これは「N秒ごとに切る」ための値ではなく、単なる入力分割の窓長。
LLM_WINDOW_SEC = 90.0
LLM_WINDOW_OVERLAP_SEC = 8.0   # 窓境界で文脈が切れないよう前後にのりしろ


# ==========================================================================
# 一次候補抽出（無音／フィラー） ― あくまで「候補」。最終判断はLLM。
# ==========================================================================

# 無音の一次検出（RMS/dBFS）。仕様書 §モジュール1 準拠。
SILENCE_DBFS_THRESHOLD = -30.0     # これ以下を無音候補とみなす
SILENCE_MIN_SEC = 0.30             # この長さ以上の無音を候補化
AUDIO_FRAME_MS = 20                # 解析フレーム長（webrtcvad 互換の 10/20/30ms）

# フィラー語（言い直し・思考停止の“候補”語彙）。
# 出現しても即カットではない。「その間が視聴体験に必要か」をLLMが判断する。
FILLER_WORDS: List[str] = [
    "あー", "ああ", "えー", "ええと", "えーと", "えっと", "えと",
    "なんか", "その", "まあ", "まぁ", "あの", "あのー", "あのう",
    "うーん", "んー", "こう", "ま", "ええ", "うん", "はい", "そのー",
]


# ==========================================================================
# テロップ（デザイン） ― 仕様書 §モジュール2-3 / 絶対制約事項 §2
# ==========================================================================

CAPTION_MAX_CHARS_PER_LINE = 12    # 1行最大12文字
CAPTION_MAX_LINES = 2              # 最大2行

# 行末に残してはならない助詞（改行の“視線”ルールの機械的最終防衛線）。
# 本来はプロンプトで厳守させる。ここは違反検知＆保守的フォールバック用。
#
# 注意: 対象は「格助詞・係助詞」など、行末に残ると意味が宙づりになるものに限る。
#   例) 「売上／が伸びる」=NG（が が宙づり）。
# 接続助詞の「て/で/し」等は文節末として自然に切れる（例:「営業代行導入で／売上3倍」）
# ため、あえて除外している（過剰検知で正しい改行を壊さないため）。
LINE_END_FORBIDDEN_PARTICLES: List[str] = [
    "は", "が", "を", "に", "へ", "と", "や", "の", "も",
    "から", "まで", "より",
]

# フォント（ウェイト別）。無ければシステムのゴシックへフォールバック。
FONT_HEADER = os.path.join(FONT_DIR, "NotoSansJP-Bold.ttf")
FONT_TELOP = os.path.join(FONT_DIR, "NotoSansJP-ExtraBold.ttf")
FONT_FALLBACKS: List[str] = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/YuGothB.ttc",
    "C:/Windows/Fonts/meiryob.ttc",
]

# テロップの色（16進）。仕様書 §モジュール2-3: 通常/黄/赤/青/金。
#   design の値（"normal"/"yellow"/"red"/"blue"/"gold"）→ 描画パラメータ。
# 「どの種類の重要性でどの色を使うか」はLLMが文脈から選ぶ（EDITOR_MIND準拠）。
CAPTION_COLORS: Dict[str, str] = {
    "normal": "#FFFFFF",   # 通常の発話
    "yellow": "#FFE000",   # 強調・キーワード
    "red":    "#FF3B30",   # 警告・否定・強い断定
    "blue":   "#3B82F6",   # 補足・冷静な整理・引用
    "gold":   "#F5C518",   # 実績・数字・結論のインパクト
}
CAPTION_DEFAULT_DESIGN = "normal"

# 描画スタイル（座布団・縁取り等はデザイン種別ごと）。
CAPTION_STROKE_COLOR = "#000000"
CAPTION_STROKE_WIDTH = 8
CAPTION_LINE_SPACING = 14
CAPTION_BOTTOM_MARGIN = 130         # 画面下端からのY
CAPTION_FONT_SIZE = 58
# design 別のフォント倍率（強調は少し大きく）。
CAPTION_SIZE_SCALE: Dict[str, float] = {
    "normal": 1.00, "yellow": 1.06, "red": 1.06, "blue": 1.00, "gold": 1.12,
}
# 座布団（背景ベタ）を敷くデザイン。数字・実績を目立たせる金/赤で使用。
CAPTION_PLATE_DESIGNS = {"gold", "red"}
CAPTION_PLATE_ALPHA = 210

# ヘッダー（動画テーマの常時表示・任意）
HEADER_ENABLED = True
HEADER_FONT_SIZE = 38
HEADER_TOP_MARGIN = 44


# ==========================================================================
# ズーム・画角 ― 仕様書 §モジュール2-3
# ==========================================================================

ZOOM_LEVELS: Dict[str, float] = {"none": 1.0, "in": 1.15, "punch": 1.25}
ZOOM_DEFAULT = "none"
ZOOM_MIN_SEC = 0.6                  # ズーム演出の最短継続（短すぎる点滅を防ぐ）


# ==========================================================================
# BGM / SE ― 仕様書 §モジュール2-3 / §モジュール3
# ==========================================================================

SE_FILES: Dict[str, str] = {
    "se_dokan": os.path.join(ASSETS_DIR, "se_dokan.mp3"),  # インパクト（どかん）
    "se_pon":   os.path.join(ASSETS_DIR, "se_pon.mp3"),    # ポップ（ぽん）
}

BGM_DEFAULT_PATH = os.path.join(ASSETS_DIR, "bgm.mp3")
BGM_BASE_DBFS = -24.0               # 通常時のBGM音量
BGM_DUCK_DBFS = -34.0               # 会話・強調時に下げる音量（ダッキング）
BGM_DUCK_ATTACK_MS = 120            # ダッキングの立ち上がり
BGM_DUCK_RELEASE_MS = 300           # ダッキングの戻り


# ==========================================================================
# レンダリング
# ==========================================================================

RENDER_FPS = 30
RENDER_PRESET = "medium"
RENDER_CODEC = "libx264"
RENDER_AUDIO_CODEC = "aac"
RENDER_THREADS = 4
