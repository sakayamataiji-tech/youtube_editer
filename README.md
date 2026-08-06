# auto_edit.py — WebマーケティングTV 全自動編集スクリプト

入力動画(.mp4)に「WebマーケティングTV」の編集スタイル（ジェットカット・テロップ・
VFX・BGM/SE）を自動適用し、`output.mp4` を書き出します。

## セットアップ

```bash
# 1) システム依存
#    ffmpeg が必要です
sudo apt install ffmpeg            # macOS: brew install ffmpeg

# 2) Python依存
pip install -r requirements.txt
#    PyTorch は環境に合わせて別途:
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3) APIキー（.env）
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env
```

### フォント・素材の配置

```
fonts/
  NotoSansJP-Bold.ttf        # ヘッダー用
  NotoSansJP-ExtraBold.ttf   # メインテロップ用
assets/
  se_pop.mp3                 # テロップ切替SE
  se_impact.mp3              # 強調・数値SE
  bgm.mp3                    # BGM（任意）
```

フォントが無い場合はシステムのゴシック体へ自動フォールバックします
（日本語グリフを含むフォントが1つも無い場合は文字化けする可能性があります）。

## 使い方

```bash
python auto_edit.py input.mp4 --bgm assets/bgm.mp3 --out output.mp4
# Whisperモデルを変更する場合
python auto_edit.py input.mp4 --model large-v3
```

## 処理パイプライン

| 段階 | 内容 |
|------|------|
| 1. Whisper | 単語レベルのタイムスタンプ付きで音声解析 |
| 2. ジェットカット | 0.20秒以上の無音・フィラー語を除去 |
| 3. Claude API | テロップ文面・スタイル・VFX・SE を構造化JSONで生成 |
| 4. 合成 | Pillowでテロップ描画 → MoviePyで映像/VFX/音声を合成 |

詳細な描画パラメータ（座標・色・フォントサイズ等）は `auto_edit.py` 冒頭の
定数セクションに集約しています。
