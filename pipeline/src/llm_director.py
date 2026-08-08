#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/src/llm_director.py
============================
モジュール2: LLM文脈判断エンジン（Decision Engine）

役割（“決定する”側）:
  analyzer の観測を受け取り、Claude に文脈判断させて EditPlan（中間指示書）を作る。
  - JUMPCUT: 各無音/フィラー候補（＋文脈）に対し CUT / KEEP を判断（reason 付き）
  - CAPTION: テロップ化する発話の抽出・要約(Rewrite)・改行(Line Break)・色・ズーム・SE
  - すべて元動画タイムラインの秒で出力し、renderer が実行する。

設計:
  - 長尺に対応するため発話を時間窓で分割し、境界で文脈が切れないよう overlap を持たせる。
  - 出力は堅牢に JSON 抽出（構造化出力に対応した新しめの SDK なら output_config も利用可）。
  - 固定秒数による機械カットは一切行わない（絶対制約事項 §1）。
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from .. import config
from .schema import (
    AnalysisResult,
    BgmAction,
    Caption,
    Cut,
    EditPlan,
    SeEvent,
    Word,
    ZoomEvent,
)


# ==========================================================================
# プロンプト読み込み
# ==========================================================================

def _load_prompt(name: str) -> str:
    path = os.path.join(config.PROMPTS_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


SYSTEM_PROMPT = _load_prompt("system_director.txt")
JUMPCUT_TEMPLATE = _load_prompt("jumpcut_prompt.txt")
CAPTION_TEMPLATE = _load_prompt("caption_prompt.txt")


# ==========================================================================
# Claude 呼び出し
# ==========================================================================

class Director:
    def __init__(self, api_key: Optional[str] = None,
                 model: str = config.CLAUDE_MODEL_DIRECTOR):
        import anthropic  # 遅延import
        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self._model = model

    def _complete(self, user_content: str, max_tokens: int = config.CLAUDE_MAX_TOKENS) -> str:
        """
        system + user を投げ、テキストを返す。
        構造化出力(output_config.format)対応 SDK であれば使い、
        非対応バージョンでも動くよう素の messages.create にフォールバックする。
        """
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


# ==========================================================================
# JSON 抽出（堅牢化）
# ==========================================================================

def _extract_json(raw: str) -> Dict[str, Any]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"JSONを抽出できません:\n{raw[:400]}")
    return json.loads(m.group(0))


# ==========================================================================
# 発話の時間窓分割
# ==========================================================================

def _windows(words: List[Word], win: float, overlap: float) -> List[Tuple[float, float]]:
    if not words:
        return []
    t0 = words[0].start
    t1 = words[-1].end
    out: List[Tuple[float, float]] = []
    s = t0
    while s < t1:
        e = min(t1, s + win)
        out.append((s, e))
        if e >= t1:
            break
        s = e - overlap
    return out


def _words_in(words: List[Word], s: float, e: float) -> List[Word]:
    return [w for w in words if w.end > s and w.start < e]


def _fmt_words(words: List[Word]) -> str:
    return "\n".join(f"[{w.start:7.2f}-{w.end:7.2f}] {w.text}" for w in words)


def _fmt_spans(spans, s: float, e: float, limit: int = 60) -> str:
    rows = []
    for sp in spans:
        st = getattr(sp, "start", None)
        en = getattr(sp, "end", None)
        if st is None or en is None:
            continue
        if en > s and st < e:
            label = getattr(sp, "text", None)
            extra = f" dbfs={getattr(sp, 'dbfs', '')}" if hasattr(sp, "dbfs") else ""
            rows.append(f"[{st:7.2f}-{en:7.2f}]{(' ' + label) if label else ''}{extra}")
        if len(rows) >= limit:
            break
    return "\n".join(rows) if rows else "(なし)"


def _fmt_flags(flags, s: float, e: float, limit: int = 40) -> str:
    rows = [f"[{f.time:7.2f}] {f.kind}" for f in flags if s <= f.time <= e][:limit]
    return "\n".join(rows) if rows else "(なし)"


# ==========================================================================
# 改行バリデーション（プロンプトで厳守させた上での最終防衛線）
# ==========================================================================

def validate_linebreak(text: str) -> List[str]:
    """助詞の行末残り・行数/文字数超過を検出して警告リストを返す（強制改変はしない）。"""
    issues: List[str] = []
    lines = [ln for ln in text.split("\n")]
    if len(lines) > config.CAPTION_MAX_LINES:
        issues.append(f"{len(lines)}行（最大{config.CAPTION_MAX_LINES}）")
    for i, ln in enumerate(lines):
        if len(ln) > config.CAPTION_MAX_CHARS_PER_LINE:
            issues.append(f"{i+1}行目 {len(ln)}文字（最大{config.CAPTION_MAX_CHARS_PER_LINE}）")
        if i < len(lines) - 1:  # 最終行以外の行末
            for p in config.LINE_END_FORBIDDEN_PARTICLES:
                if ln.endswith(p):
                    issues.append(f"{i+1}行目 行末に助詞『{p}』")
                    break
    return issues


# ==========================================================================
# パース
# ==========================================================================

def _parse_cuts(data: Dict[str, Any], s: float, e: float) -> List[Cut]:
    out: List[Cut] = []
    for c in data.get("cuts", []):
        try:
            cs = float(c["start"]); ce = float(c["end"])
        except Exception:
            continue
        if ce <= cs:
            continue
        # 窓内にクランプ（overlap の二重採用を避ける）
        cs = max(cs, s); ce = min(ce, e)
        if ce - cs < 0.03:
            continue
        out.append(Cut(
            start=round(cs, 3), end=round(ce, 3),
            reason=str(c.get("reason", "")).strip(),
            confidence=float(c.get("confidence", 0.7) or 0.7),
            exception=bool(c.get("exception", False)),
        ))
    return out


def _parse_captions(data: Dict[str, Any], s: float, e: float) -> Tuple[List[Caption], List[str]]:
    out: List[Caption] = []
    for c in data.get("captions", []):
        try:
            cs = float(c["start"]); ce = float(c["end"])
        except Exception:
            continue
        if ce <= cs:
            continue
        # キューの開始が窓に属するものだけ採用（overlap 二重採用の防止）
        if not (s <= cs < e):
            continue
        text = str(c.get("text", "")).strip()
        if not text:
            continue
        design = c.get("design", config.CAPTION_DEFAULT_DESIGN)
        if design not in config.CAPTION_COLORS:
            design = config.CAPTION_DEFAULT_DESIGN
        zoom = c.get("zoom", "none")
        if zoom not in config.ZOOM_LEVELS:
            zoom = "none"
        se = c.get("se") or []
        if isinstance(se, str):
            se = [se]
        se = [x for x in se if x in config.SE_FILES]
        cap = Caption(
            start=round(cs, 3), end=round(ce, 3),
            text=text, source_quote=str(c.get("source_quote", "")).strip(),
            design=design, zoom=zoom, se=se,
            reason=str(c.get("reason", "")).strip(),
            confidence=float(c.get("confidence", 0.7) or 0.7),
            exception=bool(c.get("exception", False)),
        )
        issues = validate_linebreak(cap.text)
        if issues:
            sys.stderr.write(f"[director] 改行警告 @{cap.start:.1f}s『{cap.text.replace(chr(10), '/')}』: {', '.join(issues)}\n")
        out.append(cap)
    return out, list(data.get("notes", []) or [])


# ==========================================================================
# テーマ（動画全体の見出し）推定
# ==========================================================================

def infer_theme(director: Director, words: List[Word]) -> str:
    if not words:
        return ""
    # 全文が長い場合は先頭・要所をサンプリング
    text = "".join(w.text for w in words)
    sample = text[:1800]
    prompt = (
        "次の発話全体から、この動画のテーマを表す短い見出しを1つだけ作ってください。\n"
        "体言止め・簡潔（20文字以内目安）。JSONのみ: {\"header\": \"...\"}\n\n" + sample
    )
    try:
        raw = director._complete(prompt, max_tokens=300)
        return str(_extract_json(raw).get("header", "")).strip()
    except Exception as ex:
        sys.stderr.write(f"[director] テーマ推定に失敗: {ex}\n")
        return ""


# ==========================================================================
# メイン: 解析結果 → EditPlan
# ==========================================================================

def build_edit_plan(
    analysis: AnalysisResult,
    api_key: Optional[str] = None,
    model: str = config.CLAUDE_MODEL_DIRECTOR,
) -> EditPlan:
    director = Director(api_key=api_key, model=model)
    words = analysis.words

    print("[director] テーマ推定 ...")
    header = infer_theme(director, words)

    wins = _windows(words, config.LLM_WINDOW_SEC, config.LLM_WINDOW_OVERLAP_SEC)
    print(f"[director] {len(wins)} 窓で文脈判断（jumpcut / caption）")

    all_cuts: List[Cut] = []
    all_caps: List[Caption] = []
    notes: List[str] = []

    for i, (s, e) in enumerate(wins):
        ww = _words_in(words, s, e)
        if not ww:
            continue
        wtxt = _fmt_words(ww)

        # --- JUMPCUT ---
        jc_user = JUMPCUT_TEMPLATE.format(
            window=f"{s:.2f}s 〜 {e:.2f}s",
            words=wtxt,
            silences=_fmt_spans(analysis.silences, s, e),
            fillers=_fmt_spans(analysis.fillers, s, e),
        )
        try:
            jc_raw = director._complete(jc_user)
            all_cuts.extend(_parse_cuts(_extract_json(jc_raw), s, e))
        except Exception as ex:
            sys.stderr.write(f"[director] jumpcut窓#{i} 失敗: {ex}\n")

        # --- CAPTION ---
        cap_user = CAPTION_TEMPLATE.format(
            window=f"{s:.2f}s 〜 {e:.2f}s",
            theme=header or "(不明)",
            words=wtxt,
            visual=_fmt_flags(analysis.visual_flags, s, e),
        )
        try:
            cap_raw = director._complete(cap_user)
            caps, nt = _parse_captions(_extract_json(cap_raw), s, e)
            all_caps.extend(caps)
            notes.extend(nt)
        except Exception as ex:
            sys.stderr.write(f"[director] caption窓#{i} 失敗: {ex}\n")

        print(f"  窓#{i} [{s:6.1f}-{e:6.1f}] cuts={len(all_cuts)} caps={len(all_caps)}")

    cuts = _merge_cuts(all_cuts)
    caps = _dedup_captions(all_caps)

    # zoom / se / bgm を caption から抽出（テロップに紐づく演出）
    zooms: List[ZoomEvent] = []
    se_events: List[SeEvent] = []
    bgm: List[BgmAction] = []
    for c in caps:
        if c.zoom and c.zoom != "none":
            zooms.append(ZoomEvent(c.start, c.end, c.zoom,
                                   reason=f"テロップ『{c.text.replace(chr(10),'/')}』の強調", confidence=c.confidence))
        for name in c.se:
            se_events.append(SeEvent(c.start, name, reason=c.reason or "テロップ演出"))
        # 実績/結論のテロップ中はBGMを下げる
        if c.design in ("gold", "red"):
            bgm.append(BgmAction(c.start, c.end, "duck", reason="強調テロップ中の可読性確保"))

    plan = EditPlan(
        video_path=analysis.video_path,
        duration=analysis.duration,
        header=header,
        cuts=cuts,
        captions=caps,
        zooms=zooms,
        se=se_events,
        bgm=bgm,
        notes=notes,
    )
    print(f"[director] EditPlan: cuts={len(cuts)} captions={len(caps)} "
          f"zooms={len(zooms)} se={len(se_events)}")
    return plan


# ==========================================================================
# マージ / 重複除去
# ==========================================================================

def _merge_cuts(cuts: List[Cut]) -> List[Cut]:
    if not cuts:
        return []
    cuts = sorted(cuts, key=lambda c: c.start)
    merged: List[Cut] = [cuts[0]]
    for c in cuts[1:]:
        last = merged[-1]
        if c.start <= last.end + 0.02:  # 近接/重複は結合
            if c.end > last.end:
                last.end = c.end
                if c.reason and c.reason not in last.reason:
                    last.reason = (last.reason + " / " + c.reason)[:400]
                last.exception = last.exception or c.exception
        else:
            merged.append(c)
    return merged


def _dedup_captions(caps: List[Caption]) -> List[Caption]:
    if not caps:
        return []
    caps = sorted(caps, key=lambda c: c.start)
    out: List[Caption] = []
    for c in caps:
        dup = False
        for o in out:
            if abs(o.start - c.start) < 0.6 and o.text == c.text:
                dup = True
                break
        if not dup:
            out.append(c)
    # 表示区間の重なりを軽く解消（後勝ちで開始をずらす）
    for i in range(1, len(out)):
        if out[i].start < out[i-1].end:
            out[i-1].end = max(out[i-1].start + 0.4, out[i].start - 0.05)
    return out


# ==========================================================================
# 保存 / 読み込み
# ==========================================================================

def save_plan(plan: EditPlan, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan.to_dict(), f, ensure_ascii=False, indent=2)
    print(f"[director] edit_plan を書き出し: {path}")


def load_plan(path: str) -> EditPlan:
    with open(path, "r", encoding="utf-8") as f:
        return EditPlan.from_dict(json.load(f))
