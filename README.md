# StockSun系 自動動画編集パイプライン

未編集の動画素材から、StockSun系YouTube動画の**編集ディレクターの意思決定**を再現して
自動編集し、`output/final.mp4` を書き出すシステムです。

再現するのは「編集ルール」ではなく「編集者がなぜその判断をしたか」です。
ジャンプカット・テロップ選択・要約・改行・強調デザイン・ズーム・BGM/SE を、
固定秒数などの機械ルールではなく **LLMによる文脈判断** で決定します。

---

## 設計思想: 「決定するAI」と「実行する編集エンジン」を分離

```
input/source.mp4
   │
   ▼  ┌───────────────────────────── ルールベース（実行）
 [analyzer]   音声・映像解析
   │          ・Whisper/Faster-Whisper で単語レベル文字起こし
   │          ・RMS/dBFS で無音“候補”を一次抽出（-30dB / 0.3s）
   │          ・(任意)OpenCV で動き・シーン変化フラグ
   ▼  ┌───────────────────────────── AI / LLM（決定）
 [llm_director]  Claude による文脈判断
   │          ・CUT / KEEP（無駄な間は切る／感情の間は残す）
   │          ・どこをテロップ化するか＋要約(Rewrite)
   │          ・視線を考えた改行（助詞を行末に残さない）
   │          ・色 / ズーム / SE / BGMダッキング
   │          ↓
   │        output/edit_plan.json  ← 編集判断の中間ファイル（各イベントに reason）
   ▼  ┌───────────────────────────── ルールベース（実行）
 [renderer]   MoviePy / FFmpeg / Pillow / pydub
   │          ・cuts を除いて連結（ジャンプカット）
   │          ・元→カット後のタイムライン再マップ
   │          ・テロップ焼付（12文字×2行の最終ガード / 助詞行末回避）
   │          ・ズーム(crop/scale) / BGMダッキング / SE打点
   ▼
output/final.mp4
```

無音・フィラーの秒数しきい値は**候補抽出のための下準備**でしかなく、
最終的な CUT/KEEP・テロップ化の可否は必ず LLM が文脈から判断します
（「平均◯秒だから◯秒ごとに切る」ような実装は禁止）。

---

## ファイル構成

| パス | 役割 |
|------|------|
| `main.py` | 統合CLI（解析→判断→レンダリング） |
| `pipeline/config.py` | フォント・色(16進)・しきい値・BGM/SEパス等の設定 |
| `pipeline/src/schema.py` | モジュール間の共通データ構造（`EditPlan` 等） |
| `pipeline/src/analyzer.py` | モジュール1: 音声・映像解析 |
| `pipeline/src/llm_director.py` | モジュール2: LLM文脈判断エンジン |
| `pipeline/src/renderer.py` | モジュール3: レンダリング・編集実行 |
| `pipeline/prompts/` | `system_director.txt` / `jumpcut_prompt.txt` / `caption_prompt.txt` |
| `pipeline/knowledge/` | `editor_knowledge.json` と正解例／反例(jsonl) |

### `pipeline/knowledge/` の注意（重要・正直な状態）

`editor_knowledge.json` と `*_examples.jsonl` は、**提供された仕様書・編集方針を
構造化したもの**で、実際のStockSun動画から抽出した統計・実例ではありません
（当該YouTubeチャンネルへは本実行環境からアクセスできないため）。
few-shot／判断基準の“たたき台”として機能します。実映像の解析データが得られ次第、
実データで置き換え・拡充する前提の設計になっています。

---

## セットアップ

```bash
# 1) システム依存: ffmpeg
sudo apt install ffmpeg          # macOS: brew install ffmpeg
#   ※ 見つからない場合は環境変数 FFMPEG_BINARY で明示指定可能。
#     imageio-ffmpeg / Playwright 同梱 ffmpeg も自動検出します。

# 2) Python依存
pip install -r requirements.txt

# 3) APIキー（.env）
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env
# 任意: 使用モデルの上書き（既定は現行の高性能モデル）
# echo 'CLAUDE_MODEL=claude-sonnet-5' >> .env   # コスト優先ならこちら
```

### 素材の配置

```
input/
  source.mp4                 # 未編集の素材動画
fonts/
  NotoSansJP-Bold.ttf        # ヘッダー用
  NotoSansJP-ExtraBold.ttf   # メインテロップ用
assets/
  se_dokan.mp3               # 強いインパクト（結論・数字・オチ）
  se_pon.mp3                 # ポップ（切替・軽い強調）
  bgm.mp3                    # BGM（任意）
```

フォントが無い場合はシステムのゴシック体へ自動フォールバックします。

---

## 使い方

```bash
# フル実行: 未編集動画 → 完成動画
python main.py --in input/source.mp4 --out output/final.mp4 --bgm assets/bgm.mp3

# 解析＋LLM判断だけ（edit_plan.json を確認してから描画したいとき）
python main.py --in input/source.mp4 --plan-only

# 既存の edit_plan.json を人が調整 → レンダリングだけやり直す
python main.py --in input/source.mp4 --from-plan output/edit_plan.json
```

### `edit_plan.json`（編集判断の中間ファイル）

AIが直接動画を書き換えるのではなく、一度この指示書を生成します。
各イベントには必ず `reason`（なぜその編集をしたか）が入ります。

```json
{
  "type": "caption",
  "start": 31.2, "end": 34.8,
  "text": "営業代行導入で\n売上3倍",
  "design": "gold", "zoom": "in", "se": ["se_dokan"],
  "reason": "直前30秒の議論の結論であり視聴者に記憶させる価値が高いため。全文ではなく因果の核だけ残した"
}
```

これにより、AIの編集判断を後から確認・改善できます。

---

## モデルについて

仕様書は `claude-3-5-sonnet` を推奨していますが、当該IDは提供終了(retired)のため、
`pipeline/config.py` の `CLAUDE_MODEL_DIRECTOR` では現行の高性能モデルを既定にしています
（`.env` の `CLAUDE_MODEL` か config の1行で差し替え可能）。文脈判断の質が編集品質に
直結するため、既定は能力重視にしています。

---

## 旧スクリプトについて

ルート直下の `auto_edit.py` は本パイプライン以前の単一ファイル版です。
新しい編集システムは `pipeline/` パッケージ＋`main.py` を使用してください。
