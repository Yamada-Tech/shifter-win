# Shifter for Windows — pre-release

Windows 向けの**非公式ポート**です。上流 ([yufenghuang/shifter](https://github.com/yufenghuang/shifter))
とは別の fork による移植で、上流の Windows サポートや公式サポートは前提にしていません。

zip を展開して `shifter.exe serve <モデル>` を実行するだけで動きます。
**Python も CUDA Toolkit もインストール不要**です（NVIDIA ドライバのみ必要）。

## 概要

| 項目 | 内容 |
|---|---|
| 配布物 | `shifter-win-x64-<version>.zip`（実測: 展開後 884 MB / zip 621 MB、3507 エントリ） |
| 対象 GPU | sm_80 / sm_86 / sm_89（CUDA arch `80;86;89` でビルド） |
| 未対応 | sm_120（RTX 50 系）、AMD GPU、CPU のみ |
| 同梱 CUDA ランタイム | `cublas64_13.dll`, `cublasLt64_13.dll`（CUDA 13.3 toolkit 由来） |
| 同梱 Python | CPython 3.11.9 embeddable（x64）+ 必要パッケージ |
| 起動 | `shifter.exe serve hif1000/Qwen3.8-27B-SQ2-GGUF` |

## 確認済み / 未確認

| 項目 | 状態 |
|---|---|
| Windows 11 Pro x64 (10.0.26340) + RTX 3090 (sm_86) + driver 621.24 | **動作確認済み** |
| `hif1000/Qwen3.8-27B-SQ2-GGUF` の serve と `/v1/chat/completions` 応答 | **確認済み** |
| KV INT8 (Hadamard + query protection) / MTP3 / CUDA graphs / native sampler | **確認済み**（上記環境で有効に起動） |
| 起動から HTTP 起動まで | **実測 104.5 秒**（weights 10.73 GiB / state 0.41 GiB / workspace 2.02 GiB） |
| zip を展開した状態で CUDA Toolkit を PATH から外して import | **確認済み**（`PATH=System32 のみ` + `CUDA_PATH` 未設定で `shifter._cuda` と `shifter_quant` が import 成功。同梱 cublas がexe と同じ folder から解決される） |
| RTX 40 系 (sm_89) | **未確認**（バイナリには含めている） |
| A100 等の sm_80 | **未確認**（バイナリには含めている） |
| 他のモデル（SQ4 / SQ8 / SHI2 / SHI4、MoE 版 Qwen3.6-35B-A3B など） | **未確認** |
| GPU 2 枚以上 | **未確認** |
| Windows 10 | **未確認** |
| RTX 50 系 (sm_120) | **未対応**（このビルドには含めない） |

## 起動の例

展開したフォルダで実行してください（`.\` 付き。Windows は既定で現在のフォルダの exe を
名前だけでは探しません。`NoDefaultCurrentDirectoryInExePath` が設定されている環境では
cmd でも名前だけでは起動しません）。

```bat
.\shifter.exe serve hif1000/Qwen3.8-27B-SQ2-GGUF
.\shifter.exe serve -m .\models\model.gguf --context-size 8192 --parallel 2
.\shifter.exe serve --help
```

よく使うオプション（詳細は `serve --help`）:

| 引数 | 既定 | 意味 |
|---|---|---|
| `--context-size N` | 8192 | 1 リクエストあたりのコンテキスト長 |
| `--parallel N` / `-np N` | 1 | 同時実行数（CUDA は 1〜8、VRAM 次第） |
| `--host` / `--port` | 127.0.0.1:8000 | 待ち受けアドレス |
| `--api-key KEY` | なし | API キーを要求 |
| `--prepared-cache` | off | 準備済み重みを保存し、2 回目以降の起動を短縮 |
| `--kv-cache-dtype` | auto（回転 INT8 + query protection） | KV キャッシュの種類 |
| `--speculative mtp\|none` | mtp | 投機デコードの on/off |
| `--log-level debug` | info | 詳細ログ |

同梱の検証スクリプト（GPU を使うのは `-Serve` 指定時）:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\test-win.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\test-win.ps1 -Serve
powershell -NoProfile -ExecutionPolicy Bypass -File .\test-win.ps1 -Serve -Quality
powershell -NoProfile -ExecutionPolicy Bypass -File .\test-win.ps1 -Serve -Bench
```

## サイズの内訳（実測）

| ファイル | 展開後 → zip 内 |
|---|---|
| `cublasLt64_13.dll` | 463.7 → 345.8 MB |
| `shifter_native_ops.dll`（sm_80/86/89 の 3 世代分） | 246.5 → 197.1 MB |
| `cublas64_13.dll` | 52.7 → 48.6 MB |
| `shifter_native_pquant_e0.dll` | 20.7 → 7.6 MB |
| numpy / tokenizers / hf_xet / pydantic など | 合計 約 50 MB |

cuBLASLt が圧縮されにくいため zip が大きくなります。sm_86 のみでビルドすれば
`shifter_native_ops.dll` は 83 MB になり、zip は約 200 MB まで減ります
（`tools/make_release.ps1 -Architectures 86`）。

## 既知の問題

- **速度の数字は、プロンプトが短いと低く出ます。** サーバが表示する
  `Prefill ... tok/s | Decode ... tok/s` は 2 秒周期の経過時間ベースで、
  アイドル時間を含むため、短い生成（例: 16 tokens）では実スループットより
  大幅に低く見えます。速度を見るには `-Bench`（256 tokens × 3 回、1 回目は
  warmup として除外）や、十分に長い回答を要求する `-Prompt` を使ってください。
- **初回起動はモデルのダウンロードが含まれます。** `Qwen3.8-27B-SQ2-GGUF` で
  約 10 GiB（実測 145.7 秒 / 1.8 GB/s）。`--prepared-cache` を付けると 2 回目以降の
  重み準備が短縮できます。
- **Windows の HF キャッシュはシンボリックリンクが使えないため、重複ファイルで
  ディスクを多く使う場合があります**（Developer Mode が有効でない場合の HF Hub の
  仕様）。`HF_HUB_DISABLE_SYMLINKS_WARNING=1` で警告は抑えられます。
- **VRAM が足りない場合は `--context-size` と `--parallel` を下げてください。**
  SQ2 で約 13 GiB（実測）が目安です。
- **GPU を他アプリ（ゲーム・描画など）と共有している状態で起動に失敗することが
  あります。** `nvidia-smi` で空きを確認してください。
- **sm_80 / sm_89 では PTX JIT が走る場合があります。** 起動が遅くなる、または
  環境依存の問題が出る可能性があります（未確認）。

## 修正した不具合

- **2 ターン目以降が `chat template rejected the request: 'dict object' has no
  attribute 'tool_calls'` で 400 になる**（本 fork で修正。上流の Windows 固有では
  なく、Linux でも同じ症状になります）。
  原因は、モデルに埋め込まれた chat template が `message.tool_calls` を
  `is defined` の確認なしに読む一方、Shifter は chat テンプレートを
  `StrictUndefined` で評価するため、`role: assistant` の履歴メッセージに
  `tool_calls` が無い場合に Jinja が例外を出していました（1 ターン目は assistant
  分岐に入らないため発生しませんでした）。
  修正は、テンプレートへ渡す直前で各メッセージに `tool_calls: []` を補う
  一般的なもので、OS 固有の分岐はありません。ツール呼び出し自体は引き続き
  HTTP API では受け付けません（`messages` は `role` と text content のみ）。
  回帰テストは `components/shifter-runtime/tests/test_chat_templates.py` に、
  GGUF に実嵌入のテンプレート
  （`tests/fixtures/qwen_chat_template.jinja`）を使うケースを追加しました。

## 報告のお願い

動かなかった場合、**動かなかった場合ほど** GitHub の Issues に報告をお願いします。
`Windows: 動作報告` テンプレートに、次の情報をすべて記入してください:

1. GPU 名
2. `nvidia-smi` の出力全体（ドライバのバージョンと CUDA Version が確認できます）
3. OS のバージョン（`winver.exe`）
4. 起動に使ったコマンド
5. 使ったモデル
6. 結果（動いた / 動かなかった）と、エラーのログ全文
