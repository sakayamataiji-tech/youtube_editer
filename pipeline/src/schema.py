#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/src/schema.py
======================
モジュール間で受け渡す共通データ構造。

設計方針:
  - analyzer は「観測（事実）」を出す: Word / SilenceSpan / VisualFlag ...
  - llm_director は「編集判断（意思決定）」を出す: EditPlan とその各イベント。
  - すべてのイベントは `reason` を必ず持つ（絶対制約事項 / PHASE 3）。
    “どう編集したか” ではなく “なぜその編集をしたか” を残すため。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


# ==========================================================================
# 観測（analyzer 出力）
# ==========================================================================

@dataclass
class Word:
    """Whisper 単語1つ（元動画タイムライン、秒）。"""
    text: str
    start: float
    end: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SilenceSpan:
    """一次抽出した無音候補区間（元動画タイムライン、秒）。"""
    start: float
    end: float
    dbfs: float = -60.0            # 区間平均音量（参考情報）

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FillerSpan:
    """フィラー語の候補区間。"""
    text: str
    start: float
    end: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VisualFlag:
    """
    映像側の変化フラグ（任意・OpenCV）。
    例: 大きな動き / 表情変化の可能性がある時刻。編集判断の補助に使う。
    """
    time: float
    kind: str                      # "motion" / "scene_change" / "face" ...
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisResult:
    """analyzer の全出力。"""
    video_path: str
    duration: float
    fps: float
    width: int
    height: int
    words: List[Word] = field(default_factory=list)
    silences: List[SilenceSpan] = field(default_factory=list)
    fillers: List[FillerSpan] = field(default_factory=list)
    visual_flags: List[VisualFlag] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_path": self.video_path,
            "duration": self.duration,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "words": [w.to_dict() for w in self.words],
            "silences": [s.to_dict() for s in self.silences],
            "fillers": [f.to_dict() for f in self.fillers],
            "visual_flags": [v.to_dict() for v in self.visual_flags],
        }


# ==========================================================================
# 編集判断（llm_director 出力）― すべて元動画タイムライン（秒）
# ==========================================================================

@dataclass
class Cut:
    """除去する区間（ジャンプカット）。KEEP は保持なので記録しない。"""
    start: float
    end: float
    reason: str                    # なぜここを切るのか（必須）
    confidence: float = 0.7
    exception: bool = False        # 通常なら残す所をあえて切った等の例外か

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Caption:
    """テロップ1枚（発話の“要約”であって字幕ではない）。"""
    start: float
    end: float
    text: str                      # 改行は "\n"。全文ではなく要約（Rewrite）
    source_quote: str = ""         # 元発話（対応づけ・検証用）
    design: str = "normal"         # normal/yellow/red/blue/gold
    zoom: str = "none"             # none/in/punch（この発話に合わせた寄せ）
    se: List[str] = field(default_factory=list)   # 打点する効果音
    reason: str = ""               # なぜテロップ化したか＋なぜこの言葉/改行か（必須）
    confidence: float = 0.7
    exception: bool = False        # 通常出す所をあえて消した/逆等の例外

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ZoomEvent:
    """テロップに紐づかない独立したズーム/画角演出。"""
    start: float
    end: float
    level: str                     # in/punch
    reason: str = ""
    confidence: float = 0.6

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SeEvent:
    """効果音の打点。"""
    time: float
    name: str                      # se_dokan / se_pon
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BgmAction:
    """BGMの状態変更（音量調整・一時停止）。"""
    start: float
    end: float
    action: str                    # "duck" / "pause" / "base"
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EditPlan:
    """
    LLMが出す中間指示書。renderer はこれだけを見て動画を組む。
    AIが直接動画を書き換えず、一度この JSON を挟むことで
    編集判断を後から確認・改善できる（PHASE 3）。
    """
    video_path: str
    duration: float
    header: str = ""                               # 動画テーマの常時表示（任意）
    cuts: List[Cut] = field(default_factory=list)
    captions: List[Caption] = field(default_factory=list)
    zooms: List[ZoomEvent] = field(default_factory=list)
    se: List[SeEvent] = field(default_factory=list)
    bgm: List[BgmAction] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)  # 横断的な考察メモ

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_path": self.video_path,
            "duration": self.duration,
            "header": self.header,
            "cuts": [c.to_dict() for c in self.cuts],
            "captions": [c.to_dict() for c in self.captions],
            "zooms": [z.to_dict() for z in self.zooms],
            "se": [s.to_dict() for s in self.se],
            "bgm": [b.to_dict() for b in self.bgm],
            "notes": self.notes,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "EditPlan":
        return EditPlan(
            video_path=d.get("video_path", ""),
            duration=float(d.get("duration", 0.0)),
            header=d.get("header", ""),
            cuts=[Cut(**c) for c in d.get("cuts", [])],
            captions=[Caption(**c) for c in d.get("captions", [])],
            zooms=[ZoomEvent(**z) for z in d.get("zooms", [])],
            se=[SeEvent(**s) for s in d.get("se", [])],
            bgm=[BgmAction(**b) for b in d.get("bgm", [])],
            notes=d.get("notes", []),
        )
