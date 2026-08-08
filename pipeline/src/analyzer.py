#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/src/analyzer.py
========================
モジュール1: 音声・映像解析（Pre-processing）

役割（ルールベース＝“実行する”側）:
  - Whisper / Faster-Whisper で単語レベルのタイムスタンプ付き文字起こし
  - RMS/dBFS による無音区間の一次抽出（webrtcvad があれば併用可）
  - （任意）OpenCV による動き/シーン変化フラグ

ここでは *判断しない*。無音やフィラーは「候補」として出すだけで、
CUT/KEEP・テロップ化は後段の LLM（llm_director）が文脈から決める。
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import wave
from typing import List, Optional, Tuple

try:
    import numpy as np
except ImportError as e:  # pragma: no cover
    sys.stderr.write("[FATAL] numpy が必要です: pip install -r requirements.txt\n")
    raise

from .. import config
from .schema import (
    AnalysisResult,
    FillerSpan,
    SilenceSpan,
    VisualFlag,
    Word,
)


# ==========================================================================
# メディア情報 / 音声抽出（ffmpeg）
# ==========================================================================

def _run(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def probe_media(video_path: str) -> Tuple[float, float, int, int]:
    """
    (duration, fps, width, height) を返す。
    ffprobe があれば使い、無ければ OpenCV → ffmpeg の順にフォールバック。
    """
    # 1) ffprobe
    if config.FFPROBE_BINARY:
        cmd = [
            config.FFPROBE_BINARY, "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate:format=duration",
            "-of", "json", video_path,
        ]
        p = _run(cmd)
        if p.returncode == 0:
            try:
                data = json.loads(p.stdout.decode("utf-8", "ignore"))
                st = data.get("streams", [{}])[0]
                w = int(st.get("width", 0))
                h = int(st.get("height", 0))
                num, den = (st.get("avg_frame_rate", "30/1").split("/") + ["1"])[:2]
                fps = float(num) / float(den) if float(den) else 30.0
                dur = float(data.get("format", {}).get("duration", 0.0))
                if w and h and dur:
                    return dur, fps, w, h
            except Exception:
                pass

    # 2) OpenCV
    try:
        import cv2  # type: ignore
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        dur = (n / fps) if fps else 0.0
        if w and h and dur:
            return dur, fps, w, h
    except Exception:
        pass

    # 3) 最低限のフォールバック
    return 0.0, 30.0, 1920, 1080


def extract_audio_wav(video_path: str, out_wav: str, sr: int = 16000) -> str:
    """動画から 16kHz/mono/16bit の WAV を抽出（無音解析用）。"""
    if not config.FFMPEG_BINARY:
        raise RuntimeError(
            "ffmpeg が見つかりません。config.FFMPEG_BINARY を設定してください。"
        )
    cmd = [
        config.FFMPEG_BINARY, "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16",
        out_wav,
    ]
    p = _run(cmd)
    if p.returncode != 0 or not os.path.isfile(out_wav):
        raise RuntimeError(
            "音声抽出に失敗しました:\n" + p.stderr.decode("utf-8", "ignore")[:800]
        )
    return out_wav


# ==========================================================================
# Whisper 文字起こし（単語レベル）
# ==========================================================================

def transcribe(video_path: str, model_size: str = "medium") -> List[Word]:
    """
    faster-whisper があれば優先（速い・省メモリ）、無ければ openai-whisper。
    単語レベルのタイムスタンプ付きで返す。
    """
    # 1) faster-whisper
    try:
        from faster_whisper import WhisperModel  # type: ignore

        print(f"[analyzer] faster-whisper({model_size}) で解析中 ...")
        model = WhisperModel(model_size, device="auto", compute_type="auto")
        segments, _info = model.transcribe(
            video_path, language="ja", word_timestamps=True, vad_filter=False,
        )
        words: List[Word] = []
        for seg in segments:
            for w in (seg.words or []):
                tok = (w.word or "").strip()
                if tok:
                    words.append(Word(tok, float(w.start), float(w.end)))
        print(f"[analyzer] → {len(words)} 単語")
        return words
    except ImportError:
        pass

    # 2) openai-whisper
    import whisper  # type: ignore

    print(f"[analyzer] openai-whisper({model_size}) で解析中 ...")
    model = whisper.load_model(model_size)
    result = model.transcribe(
        video_path, language="ja", word_timestamps=True, verbose=False,
    )
    words = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            tok = (w.get("word", "") or "").strip()
            if tok:
                words.append(Word(tok, float(w["start"]), float(w["end"])))
    print(f"[analyzer] → {len(words)} 単語")
    return words


# ==========================================================================
# 無音の一次抽出（RMS/dBFS）
# ==========================================================================

def _read_wav_mono(path: str) -> Tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return samples, sr
    samples /= 32768.0
    return samples, sr


def detect_silences(
    wav_path: str,
    threshold_dbfs: float = config.SILENCE_DBFS_THRESHOLD,
    min_sec: float = config.SILENCE_MIN_SEC,
    frame_ms: int = config.AUDIO_FRAME_MS,
) -> List[SilenceSpan]:
    """
    フレーム単位の RMS(dBFS) を計算し、しきい値以下が min_sec 以上続く区間を
    「無音候補」として返す。※ これは候補抽出であって最終カットではない。
    """
    samples, sr = _read_wav_mono(wav_path)
    if samples.size == 0:
        return []

    frame_len = max(1, int(sr * frame_ms / 1000))
    n_frames = samples.size // frame_len
    if n_frames == 0:
        return []

    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    dbfs = 20.0 * np.log10(rms + 1e-12)

    is_silent = dbfs <= threshold_dbfs
    spans: List[SilenceSpan] = []
    i = 0
    while i < n_frames:
        if is_silent[i]:
            j = i
            while j < n_frames and is_silent[j]:
                j += 1
            start = i * frame_ms / 1000.0
            end = j * frame_ms / 1000.0
            if end - start >= min_sec:
                avg = float(np.mean(dbfs[i:j]))
                spans.append(SilenceSpan(round(start, 3), round(end, 3), round(avg, 1)))
            i = j
        else:
            i += 1
    print(f"[analyzer] 無音候補 {len(spans)} 区間（>= {min_sec}s / <= {threshold_dbfs}dBFS）")
    return spans


# ==========================================================================
# フィラー候補（文字起こしから）
# ==========================================================================

def _clean_token(tok: str) -> str:
    for ch in "、。,.！？!?… 　\n\t":
        tok = tok.replace(ch, "")
    return tok


def detect_fillers(words: List[Word]) -> List[FillerSpan]:
    out: List[FillerSpan] = []
    for w in words:
        if _clean_token(w.text) in config.FILLER_WORDS:
            out.append(FillerSpan(w.text, w.start, w.end))
    print(f"[analyzer] フィラー候補 {len(out)} 語")
    return out


# ==========================================================================
# 映像フラグ（任意・OpenCV）
# ==========================================================================

def detect_visual_flags(
    video_path: str, fps: float, sample_hz: float = 3.0, max_flags: int = 400
) -> List[VisualFlag]:
    """
    フレーム差分で大きな動き / シーン変化の時刻を粗く拾う（任意）。
    表情や画角切替の“ヒント”として編集判断の補助に使う。cv2 が無ければ空。
    """
    try:
        import cv2  # type: ignore
    except Exception:
        return []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    step = max(1, int(round((fps or 30.0) / max(0.5, sample_hz))))
    flags: List[VisualFlag] = []
    prev = None
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                small = cv2.resize(frame, (160, 90))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev is not None:
                    diff = float(np.mean(cv2.absdiff(gray, prev)))
                    if diff > 18.0:
                        t = idx / (fps or 30.0)
                        kind = "scene_change" if diff > 40.0 else "motion"
                        flags.append(VisualFlag(round(t, 3), kind, round(diff, 1)))
                prev = gray
        idx += 1
        if len(flags) >= max_flags:
            break
    cap.release()
    print(f"[analyzer] 映像フラグ {len(flags)} 件")
    return flags


# ==========================================================================
# エントリポイント
# ==========================================================================

def analyze(
    video_path: str,
    model_size: str = "medium",
    tmp_dir: Optional[str] = None,
    with_visual: bool = True,
) -> AnalysisResult:
    if not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)

    tmp_dir = tmp_dir or os.path.join(config.OUTPUT_DIR, "_work")
    os.makedirs(tmp_dir, exist_ok=True)

    dur, fps, w, h = probe_media(video_path)

    words = transcribe(video_path, model_size=model_size)
    if dur <= 0 and words:
        dur = max(x.end for x in words)

    wav = extract_audio_wav(video_path, os.path.join(tmp_dir, "audio16k.wav"))
    silences = detect_silences(wav)
    fillers = detect_fillers(words)

    visual_flags: List[VisualFlag] = []
    if with_visual:
        visual_flags = detect_visual_flags(video_path, fps)

    return AnalysisResult(
        video_path=video_path,
        duration=round(dur, 3),
        fps=fps,
        width=w,
        height=h,
        words=words,
        silences=silences,
        fillers=fillers,
        visual_flags=visual_flags,
    )
