#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/src/renderer.py
========================
モジュール3: レンダリング・編集実行エンジン（FFmpeg / MoviePy）

役割（“実行する”側・判断はしない）:
  EditPlan（中間指示書）に忠実に従い、実際の動画を組み上げる。
  1) ジャンプカット: cuts を除いた区間を連結
  2) タイムライン再マップ: 元時刻 → カット後時刻（テロップ/ズーム/SEの打点を合わせる）
  3) テロップ焼き付け: Pillow で描画（12文字×2行の最終ガード・助詞行末回避つき）
  4) ズーム: crop/scale
  5) 音声: 元音声 + BGM(ダッキング) + SE ミキシング
  6) 書き出し: output/final.mp4
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    sys.stderr.write("[FATAL] numpy / Pillow が必要です\n")
    raise

from .. import config
from .schema import Caption, EditPlan


# ==========================================================================
# タイムライン再マップ（元 → カット後）
# ==========================================================================

class TimelineMap:
    """cuts を除いた保持区間から、元時刻→カット後時刻への写像を作る。"""

    def __init__(self, duration: float, cuts: List[Tuple[float, float]]):
        self.keep: List[Tuple[float, float]] = self._invert(duration, cuts)
        # 各保持区間の開始に対応するカット後オフセット
        self._offsets: List[float] = []
        acc = 0.0
        for (s, e) in self.keep:
            self._offsets.append(acc)
            acc += (e - s)
        self.total = acc

    @staticmethod
    def _invert(duration: float, cuts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        cuts = sorted((max(0.0, s), min(duration, e)) for s, e in cuts if e > s)
        keep: List[Tuple[float, float]] = []
        cur = 0.0
        for (s, e) in cuts:
            if s > cur:
                keep.append((cur, s))
            cur = max(cur, e)
        if cur < duration:
            keep.append((cur, duration))
        if not keep:
            keep = [(0.0, duration)]
        return keep

    def _seg_index(self, t: float) -> Optional[int]:
        for i, (s, e) in enumerate(self.keep):
            if s <= t < e:
                return i
        return None

    def map_point(self, t: float, prefer: str = "forward") -> float:
        """
        元時刻 t をカット後時刻へ。t がカット内なら最寄りの保持境界へスナップ。
        prefer="forward": 開始点向け（次の保持へ）, "back": 終了点向け（前の保持へ）。
        """
        idx = self._seg_index(t)
        if idx is not None:
            s, _ = self.keep[idx]
            return self._offsets[idx] + (t - s)
        # カット内 → スナップ
        if prefer == "back":
            for i in range(len(self.keep) - 1, -1, -1):
                s, e = self.keep[i]
                if e <= t:
                    return self._offsets[i] + (e - s)
            return 0.0
        else:
            for i, (s, e) in enumerate(self.keep):
                if s >= t:
                    return self._offsets[i]
            return self.total

    def map_interval(self, a: float, b: float) -> Optional[Tuple[float, float]]:
        ma = self.map_point(a, "forward")
        mb = self.map_point(b, "back")
        if mb <= ma + 0.05:
            return None
        return (round(ma, 3), round(mb, 3))


# ==========================================================================
# フォント
# ==========================================================================

_FONT_CACHE: Dict[Tuple[str, int], "ImageFont.FreeTypeFont"] = {}


def _resolve_font(preferred: str) -> Optional[str]:
    if os.path.isfile(preferred):
        return preferred
    for c in config.FONT_FALLBACKS:
        if os.path.isfile(c):
            return c
    return None


def _font(preferred: str, size: int) -> "ImageFont.FreeTypeFont":
    key = (preferred, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    path = _resolve_font(preferred)
    if path:
        try:
            f = ImageFont.truetype(path, size)
            _FONT_CACHE[key] = f
            return f
        except OSError:
            pass
    sys.stderr.write("[renderer] 日本語フォント未検出。既定フォントで代替（文字化けの可能性）。\n")
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def _hex(c: str) -> Tuple[int, int, int, int]:
    c = c.lstrip("#")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), 255)


# ==========================================================================
# テロップ改行の最終ガード（助詞行末回避つき）
# ==========================================================================

def _safe_wrap(text: str) -> List[str]:
    """
    LLM出力を尊重しつつ、12文字×2行の最終ガードをかける。
    行末に助詞が残る場合は、その助詞を次行の先頭へ送って視線を守る。
    """
    lines = [ln for ln in text.split("\n") if ln.strip() != ""]
    # 12文字超は素朴に折り返し
    wrapped: List[str] = []
    for ln in lines:
        while len(ln) > config.CAPTION_MAX_CHARS_PER_LINE:
            wrapped.append(ln[: config.CAPTION_MAX_CHARS_PER_LINE])
            ln = ln[config.CAPTION_MAX_CHARS_PER_LINE :]
        wrapped.append(ln)

    # 行末助詞を次行頭へ送る（最終行以外）
    fixed: List[str] = []
    carry = ""
    for i, ln in enumerate(wrapped):
        ln = carry + ln
        carry = ""
        if i < len(wrapped) - 1:
            for p in sorted(config.LINE_END_FORBIDDEN_PARTICLES, key=len, reverse=True):
                if ln.endswith(p) and len(ln) > len(p):
                    carry = p
                    ln = ln[: -len(p)]
                    break
        fixed.append(ln)
    if carry:
        fixed.append(carry)

    # 2行に丸める（超過は結合）
    if len(fixed) > config.CAPTION_MAX_LINES:
        head = fixed[: config.CAPTION_MAX_LINES - 1]
        tail = "".join(fixed[config.CAPTION_MAX_LINES - 1 :])
        fixed = head + [tail[: config.CAPTION_MAX_CHARS_PER_LINE]]
    return [ln for ln in fixed if ln != ""]


# ==========================================================================
# オーバーレイ描画（RGBA）
# ==========================================================================

def _measure(font, lines: List[str], spacing: int) -> Tuple[int, int, List[int]]:
    heights, maxw = [], 0
    for ln in lines:
        bbox = font.getbbox(ln or " ")
        maxw = max(maxw, bbox[2] - bbox[0])
        heights.append(bbox[3] - bbox[1])
    total = sum(heights) + spacing * max(0, len(lines) - 1)
    return maxw, total, heights


def render_caption_overlay(size: Tuple[int, int], cap: Caption) -> "Image.Image":
    W, H = size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    lines = _safe_wrap(cap.text)
    if not lines:
        return overlay
    draw = ImageDraw.Draw(overlay)

    scale = config.CAPTION_SIZE_SCALE.get(cap.design, 1.0)
    size_pt = int(config.CAPTION_FONT_SIZE * scale)
    font = _font(config.FONT_TELOP, size_pt)
    color = _hex(config.CAPTION_COLORS.get(cap.design, "#FFFFFF"))

    block_w, block_h, heights = _measure(font, lines, config.CAPTION_LINE_SPACING)
    block_x = (W - block_w) // 2
    block_bottom = H - config.CAPTION_BOTTOM_MARGIN
    block_top = block_bottom - block_h

    # 座布団（金/赤）
    if cap.design in config.CAPTION_PLATE_DESIGNS:
        pad_x, pad_y = 26, 14
        plate = _hex(config.CAPTION_COLORS[cap.design])
        plate = (plate[0], plate[1], plate[2], config.CAPTION_PLATE_ALPHA)
        # 金/赤の座布団の上は文字を暗くして可読性を確保
        color = (20, 20, 20, 255)
        draw.rounded_rectangle(
            (block_x - pad_x, block_top - pad_y, block_x + block_w + pad_x, block_bottom + pad_y),
            radius=12, fill=plate,
        )
        stroke_w, stroke_fill = 0, None
    else:
        stroke_w = config.CAPTION_STROKE_WIDTH
        stroke_fill = _hex(config.CAPTION_STROKE_COLOR)

    y = block_top
    for ln, h in zip(lines, heights):
        bbox = font.getbbox(ln or " ")
        lw = bbox[2] - bbox[0]
        x = (W - lw) // 2 - bbox[0]
        draw.text((x, y - bbox[1]), ln, font=font, fill=color,
                  stroke_width=stroke_w, stroke_fill=stroke_fill)
        y += h + config.CAPTION_LINE_SPACING
    return overlay


def render_header_overlay(size: Tuple[int, int], header: str) -> "Image.Image":
    W, H = size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not header:
        return overlay
    draw = ImageDraw.Draw(overlay)
    font = _font(config.FONT_HEADER, config.HEADER_FONT_SIZE)
    bbox = font.getbbox(header)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 28, 14
    box_w, box_h = tw + pad_x * 2, th + pad_y * 2
    box_x = (W - box_w) // 2
    box_y = config.HEADER_TOP_MARGIN
    draw.rounded_rectangle((box_x, box_y, box_x + box_w, box_y + box_h),
                           radius=10, fill=(0, 0, 0, 180))
    draw.text((box_x + pad_x - bbox[0], box_y + pad_y - bbox[1]), header,
              font=font, fill=(255, 255, 255, 255))
    return overlay


# ==========================================================================
# ズーム（フレーム変換）
# ==========================================================================

def _zoom_frame(frame: "np.ndarray", level: float) -> "np.ndarray":
    if level <= 1.0:
        return frame
    h, w = frame.shape[:2]
    cw, ch = int(w / level), int(h / level)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    crop = frame[y0:y0 + ch, x0:x0 + cw]
    return np.asarray(Image.fromarray(crop).resize((w, h), Image.LANCZOS))


# ==========================================================================
# 音声（BGM ダッキング + SE）
# ==========================================================================

def _seg_from_any(AudioSegment, path: str, tmp_dir: str):
    """
    任意形式の音声を AudioSegment に読み込む。
    mp3等の圧縮音源は pydub が ffprobe を要求するため、既知の
    config.FFMPEG_BINARY で一旦 WAV へデコードしてから読む（ffprobe非依存）。
    """
    import hashlib
    if path.lower().endswith(".wav"):
        return AudioSegment.from_file(path)  # wav は pydub の高速パス（probe不要）
    if not config.FFMPEG_BINARY:
        return AudioSegment.from_file(path)  # 最終手段（環境に ffprobe があれば動く）
    key = hashlib.md5(path.encode("utf-8")).hexdigest()[:8]
    wav = os.path.join(tmp_dir, f"_dec_{key}.wav")
    if not os.path.isfile(wav):
        import subprocess
        subprocess.run(
            [config.FFMPEG_BINARY, "-y", "-i", path, "-ac", "2", "-ar", "44100", wav],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    return AudioSegment.from_file(wav)


def _build_audio(base_clip, plan: EditPlan, tmap: TimelineMap,
                 total_dur: float, bgm_path: Optional[str], tmp_dir: str):
    from moviepy.editor import AudioFileClip
    try:
        from pydub import AudioSegment
    except ImportError:
        sys.stderr.write("[renderer] pydub 未導入。元音声のみ使用します。\n")
        return base_clip.audio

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

    # BGM（ダッキング）
    if bgm_path and os.path.isfile(bgm_path):
        bgm = _seg_from_any(AudioSegment, bgm_path, tmp_dir)
        # ベース音量へ
        base_gain = config.BGM_BASE_DBFS - bgm.dBFS
        looped = AudioSegment.empty()
        while len(looped) < target_ms:
            looped += bgm
        looped = (looped[:target_ms]).apply_gain(base_gain)

        # duck/pause 区間を反映（EditPlan の bgm はカット後時刻へ再マップ）
        for act in plan.bgm:
            mapped = tmap.map_interval(act.start, act.end)
            if not mapped:
                continue
            a, b = int(mapped[0] * 1000), int(mapped[1] * 1000)
            seg = looped[a:b]
            if act.action == "pause":
                seg = seg - 60  # 実質ミュート
            elif act.action == "duck":
                seg = seg.apply_gain(config.BGM_DUCK_DBFS - config.BGM_BASE_DBFS)
            looped = looped[:a] + seg + looped[b:]
        looped = looped[:target_ms]
        mix = mix.overlay(looped)
    elif bgm_path:
        sys.stderr.write(f"[renderer] BGM未検出: {bgm_path}\n")

    # SE（打点を再マップして重畳）
    se_cache: Dict[str, Optional["AudioSegment"]] = {}
    for ev in plan.se:
        path = config.SE_FILES.get(ev.name)
        if not path:
            continue
        if ev.name not in se_cache:
            se_cache[ev.name] = _seg_from_any(AudioSegment, path, tmp_dir) if os.path.isfile(path) else None
            if se_cache[ev.name] is None:
                sys.stderr.write(f"[renderer] SE未検出: {path}\n")
        seg = se_cache[ev.name]
        if seg is None:
            continue
        pos = int(tmap.map_point(ev.time, "forward") * 1000)
        mix = mix.overlay(seg, position=max(0, pos))

    out_wav = os.path.join(tmp_dir, "mixed.wav")
    mix.export(out_wav, format="wav")
    return AudioFileClip(out_wav)


# ==========================================================================
# 本体
# ==========================================================================

def render(plan: EditPlan, out_path: str, bgm_path: Optional[str] = None,
           tmp_dir: Optional[str] = None) -> None:
    from moviepy.editor import (
        VideoFileClip, concatenate_videoclips, CompositeVideoClip, ImageClip,
    )

    tmp_dir = tmp_dir or tempfile.mkdtemp(prefix="render_")
    os.makedirs(tmp_dir, exist_ok=True)

    src = VideoFileClip(plan.video_path)
    W, H = src.size
    duration = plan.duration or src.duration

    # 1) ジャンプカット
    tmap = TimelineMap(duration, [(c.start, c.end) for c in plan.cuts])
    subclips = [src.subclip(s, min(e, src.duration)) for (s, e) in tmap.keep]
    base = concatenate_videoclips(subclips) if subclips else src
    total = base.duration

    # 2) ズーム（caption.zoom と独立 zooms の両方をカット後時刻へ）
    regions: List[Tuple[float, float, float]] = []
    for z in plan.zooms:
        mapped = tmap.map_interval(z.start, z.end)
        if mapped:
            regions.append((mapped[0], mapped[1], config.ZOOM_LEVELS.get(z.level, 1.0)))
    if regions:
        def zoom_tf(get_frame, t):
            frame = get_frame(t)
            for (a, b, lv) in regions:
                if a <= t < b:
                    return _zoom_frame(frame, lv)
            return frame
        base = base.fl(zoom_tf, apply_to=[])

    # 3) オーバーレイ（ヘッダー + テロップ）
    layers = [base]
    if config.HEADER_ENABLED and plan.header:
        ov = render_header_overlay((W, H), plan.header)
        layers.append(_overlay_clip(ImageClip, ov, total, 0.0))

    for cap in plan.captions:
        mapped = tmap.map_interval(cap.start, cap.end)
        if not mapped:
            continue
        a, b = mapped
        dur = max(0.3, b - a)
        ov = render_caption_overlay((W, H), cap)
        layers.append(_overlay_clip(ImageClip, ov, dur, a))

    composite = CompositeVideoClip(layers, size=(W, H)).set_duration(total)

    # 4) 音声
    audio = _build_audio(base, plan, tmap, total, bgm_path, tmp_dir)
    if audio is not None:
        composite = composite.set_audio(audio)

    # 5) 書き出し
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    composite.write_videofile(
        out_path, fps=config.RENDER_FPS, codec=config.RENDER_CODEC,
        audio_codec=config.RENDER_AUDIO_CODEC, preset=config.RENDER_PRESET,
        threads=config.RENDER_THREADS,
        temp_audiofile=os.path.join(tmp_dir, "final_audio.m4a"), remove_temp=True,
    )
    src.close(); composite.close()
    print(f"[renderer] 完了: {out_path}（尺 {total:.1f}s / 元 {duration:.1f}s）")


def _overlay_clip(ImageClip, overlay: "Image.Image", duration: float, start: float):
    arr = np.array(overlay)
    clip = ImageClip(arr[:, :, :3]).set_duration(duration).set_start(start)
    mask = ImageClip(arr[:, :, 3] / 255.0, ismask=True).set_duration(duration).set_start(start)
    return clip.set_mask(mask)
