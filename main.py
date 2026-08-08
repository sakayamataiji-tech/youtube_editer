#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py
=======
統合CLI: 未編集動画 → StockSun系の編集思想で自動編集 → output/final.mp4

処理フロー（決定するAI と 実行する編集エンジンを分離）:
    input/source.mp4
      → [analyzer]      音声・映像解析（Whisper / 無音抽出 / 映像フラグ）
      → [llm_director]  文脈判断（CUT/KEEP・テロップ選択/要約/改行・演出）→ edit_plan.json
      → [renderer]      ジャンプカット・テロップ焼付・ズーム・BGM/SE → final.mp4

使い方:
    # フル実行
    python main.py --in input/source.mp4 --out output/final.mp4 --bgm assets/bgm.mp3

    # 解析＋判断だけ（レンダリングせず edit_plan.json を確認）
    python main.py --in input/source.mp4 --plan-only

    # 既存の edit_plan.json からレンダリングだけやり直す（判断を人が調整→再描画）
    python main.py --in input/source.mp4 --from-plan output/edit_plan.json

環境変数(.env):
    ANTHROPIC_API_KEY=sk-ant-...
    CLAUDE_MODEL=claude-opus-5        # 任意（既定は config の値）
    FFMPEG_BINARY=/path/to/ffmpeg     # 任意（自動検出できない場合）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

from pipeline import config
from pipeline.src import analyzer, llm_director, renderer


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


def _require_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.stderr.write(
            "[FATAL] ANTHROPIC_API_KEY が未設定です。プロジェクト直下の .env に\n"
            "    ANTHROPIC_API_KEY=sk-ant-...\n を記載してください。\n"
        )
        sys.exit(1)
    return key


def run(video_path: str, out_path: str, bgm_path: Optional[str],
        plan_path: str, model_size: str, plan_only: bool,
        from_plan: Optional[str], with_visual: bool) -> None:

    if not os.path.isfile(video_path):
        sys.stderr.write(f"[FATAL] 入力動画が見つかりません: {video_path}\n")
        sys.exit(1)

    # --- 既存プランからレンダリングだけ ---
    if from_plan:
        if not os.path.isfile(from_plan):
            sys.stderr.write(f"[FATAL] edit_plan が見つかりません: {from_plan}\n")
            sys.exit(1)
        print(f"[main] 既存プランからレンダリング: {from_plan}")
        plan = llm_director.load_plan(from_plan)
        # 入力パスは差し替え可能に（プランの video_path よりCLI優先）
        plan.video_path = video_path
        renderer.render(plan, out_path, bgm_path=bgm_path)
        return

    # --- 1) 解析 ---
    print("=" * 60)
    print("[main] (1/3) 音声・映像解析")
    analysis = analyzer.analyze(video_path, model_size=model_size, with_visual=with_visual)

    # 解析生データも残す（後の横断分析・改善のため）
    raw_path = os.path.join(config.OUTPUT_DIR, "analysis.json")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(analysis.to_dict(), f, ensure_ascii=False, indent=2)
    print(f"[main] 解析データ: {raw_path}")

    # --- 2) 文脈判断（LLM）→ edit_plan.json ---
    print("=" * 60)
    print("[main] (2/3) LLM文脈判断（CUT/KEEP・テロップ・演出）")
    api_key = _require_api_key()
    plan = llm_director.build_edit_plan(analysis, api_key=api_key,
                                        model=os.environ.get("CLAUDE_MODEL", config.CLAUDE_MODEL_DIRECTOR))
    llm_director.save_plan(plan, plan_path)

    if plan_only:
        print("[main] --plan-only 指定のためレンダリングをスキップしました。")
        print(f"       編集判断を確認/調整: {plan_path}")
        return

    # --- 3) レンダリング ---
    print("=" * 60)
    print("[main] (3/3) レンダリング")
    renderer.render(plan, out_path, bgm_path=bgm_path)
    print("=" * 60)
    print(f"[main] 完成: {out_path}")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="StockSun系 自動動画編集パイプライン")
    p.add_argument("--in", dest="input", default=config.DEFAULT_INPUT,
                   help=f"入力動画 (既定: {config.DEFAULT_INPUT})")
    p.add_argument("--out", dest="output", default=config.DEFAULT_OUTPUT,
                   help=f"出力動画 (既定: {config.DEFAULT_OUTPUT})")
    p.add_argument("--bgm", default=None, help="BGMファイル(.mp3等)。省略可")
    p.add_argument("--plan", default=config.DEFAULT_EDIT_PLAN,
                   help=f"edit_plan.json 出力先 (既定: {config.DEFAULT_EDIT_PLAN})")
    p.add_argument("--model", default="medium",
                   choices=["tiny", "base", "small", "medium", "large-v3"],
                   help="Whisperモデルサイズ (既定: medium)")
    p.add_argument("--plan-only", action="store_true",
                   help="解析＋LLM判断のみ。edit_plan.json を出して終了")
    p.add_argument("--from-plan", default=None,
                   help="既存の edit_plan.json からレンダリングだけ実行")
    p.add_argument("--no-visual", action="store_true",
                   help="OpenCVによる映像フラグ抽出をスキップ")
    return p.parse_args(argv)


def main() -> None:
    _load_env()
    args = parse_args()
    bgm = args.bgm
    if bgm is None and os.path.isfile(config.BGM_DEFAULT_PATH):
        bgm = config.BGM_DEFAULT_PATH
    try:
        run(args.input, args.output, bgm, args.plan, args.model,
            args.plan_only, args.from_plan, with_visual=not args.no_visual)
    except KeyboardInterrupt:
        sys.stderr.write("\n[中断] ユーザーによって処理が中断されました。\n")
        sys.exit(130)


if __name__ == "__main__":
    main()
