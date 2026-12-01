Shifter for Windows (unofficial port)
=====================================

重要: これは Windows 向けの非公式ポートです
--------------------------------------------------
このビルドは Shifter (上流: yufenghuang/shifter) とは別の fork による
Windows への移植版です。上流の Windows サポートや公式サポートは前提として
いません。Linux 向けの公式手順・公式 wheel とは別物だと思ってください。

動作を確認済みの環境 (これだけです)
--------------------------------------------------
  OS      : Windows 11 Pro x64 (10.0.26340)
  GPU     : NVIDIA GeForce RTX 3090 (compute capability 8.6 / sm_86)
  driver  : 621.24 (nvidia-smi に表示される値)
  model   : hif1000/Qwen3.8-27B-SQ2-GGUF
  確認内容: shifter.exe serve で HTTP サーバが起動し、
            /v1/chat/completions が応答することまで確認済み

まだ確認していないもの
--------------------------------------------------
  * RTX 40 系 (sm_89)   ... バイナリには含めていますが実機未確認
  * A100 等の sm_80     ... バイナリには含めていますが実機未確認
  * 他のモデル (SQ4 / SQ8 / SHI2 / SHI4、MoE 版 Qwen3.6-35B-A3B など)
  * GPU を 2 枚以上使う構成
  * Windows 11 以外の OS (Windows 10 など)

対応していないもの
--------------------------------------------------
  * RTX 50 系 (sm_120 / Blackwell) はこのビルドでは動きません
    (CUDA アーキテクチャ 80 / 86 / 89 のみを対象にしています)
  * AMD GPU、内蔵 GPU、CPU のみでの実行には対応していません

必要要件
--------------------------------------------------
  * NVIDIA グラフィックスドライバ (CUDA 13.3 を実行できるもの)
    確認環境では 621.24 です。nvidia-smi の右上に "CUDA Version" として
    表示される値が 13.3 以上であれば動きます。それより低い場合は
    ドライバを更新してください。
  * Python も CUDA Toolkit もインストール不要です (この zip に同梱済み)。
  * GPU メモリ: Qwen3.8-27B-SQ2 で weights 10.7 GiB + state 0.4 GiB +
    workspace 2.0 GiB = 約 13 GiB が必要でした (実測)。24 GiB 級の GPU を
    前提にしています。
  * ディスク: モデル本体のダウンロードに約 10 GiB、
    展開後のこのフォルダに約 900 MB が必要です (zip は約 620 MB)。
    sm_80 / sm_86 / sm_89 の 3 世代分を同梱しているためこの大きさです。

起動の例
--------------------------------------------------
  zip を任意のフォルダに展開して、そのフォルダで実行してください。
  インストールは不要です (展開するだけです)。

  REM / PowerShell では、展開したフォルダに移動して .\shifter.exe と指定してください。
  REM Windows は既定で「今いるフォルダの exe」を名前だけで見つけません
  REM (PowerShell は常に .\ が必要。また NoDefaultCurrentDirectoryInExePath が設定
  REM されている環境では、cmd でも名前だけでは見つかりません)。
  REM FullName を使う方法: C:\shifter\shifter-win-x64-0.1.0\shifter.exe serve ...

  REM Hugging Face のリポジトリを指定 (初回はダウンロード)
  .\shifter.exe serve hif1000/Qwen3.8-27B-SQ2-GGUF

  REM ローカルの GGUF を指定
  .\shifter.exe serve -m .\models\model.gguf --context-size 8192 --parallel 2

  よく使うオプション
    --host 0.0.0.0 --port 8000   待ち受けアドレス (既定 127.0.0.1:8000)
    --api-key XXXX               API キーを要求する
    --context-size 8192          1 リクエストあたりのコンテキスト長 (既定 8192)
    --parallel 2                 同時実行数 (既定 1。CUDA では 1〜8、VRAM 次第)
    --prepared-cache             準備済みの重みをキャッシュし、2 回目以降の起動を速める
    --kv-cache-dtype auto        KV キャッシュ (auto / int8-protected / int8 / bf16)
    --kv-cache-rotation qkv      KV 回転 (none / qk / v / qkv)
    --speculative mtp|none       投機デコード (MTP) を有効/無効。既定は mtp
    --speculative-tokens 3       MTP の draft 深さ (既定 3)
    --max-batch-tokens 4096      1 バッチのトークン予算
    --log-level debug            詳細ログ
  すべての引数は .\shifter.exe serve --help で確認できます。

  検証用スクリプト (Windows 版) も同梱しています (展開したフォルダで実行)。
    powershell -File .\test-win.ps1                import 確認と VRAM 表示 (GPU で計算しない)
    powershell -File .\test-win.ps1 -Serve         サーバを起動して 1 回生成 (GPU を使う)
    powershell -File .\test-win.ps1 -Serve -Quality  品質確認の 3 質問
    powershell -File .\test-win.ps1 -Serve -Bench    同一質問を 3 回で生成速度

要求してみる (OpenAI 互換)
--------------------------------------------------
  curl.exe http://127.0.0.1:8000/health
  curl.exe -X POST http://127.0.0.1:8000/v1/chat/completions ^
    -H "Content-Type: application/json" ^
    -d "{\"model\":\"hif1000/Qwen3.8-27B-SQ2-GGUF\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":16}"

このフォルダの中身
--------------------------------------------------
  shifter.exe            起動用の小さなランチャ (同梱の python を起動するだけ)
  python\                埋め込み版 Python 3.11 と、インストール済みパッケージ
  python\cublas64_13.dll     cuBLAS のランタイム (同梱済み。CUDA Toolkit は不要)
  python\cublasLt64_13.dll   cuBLASLt のランタイム
  python\msvcp140.dll 等      Visual C++ ランタイム
  licenses\              CUDA EULA / Python / CUTLASS などのライセンス
  LICENSE / NOTICE       本プロジェクトのライセンスと帰属表記
  README-win.txt         このファイル

ライセンス
--------------------------------------------------
  本ソフトウェアは Apache-2.0 (LICENSE 参照) です。
  同梱する CUDA ランタイム、Python、CUTLASS 等は各自のライセンスに従います。
  licenses\ フォルダを参照してください。

動かなかった場合の報告のお願い
--------------------------------------------------
  GitHub の Issues に報告してください。その際、次の情報をすべて添えてください。
    1. GPU 名 (例: NVIDIA GeForce RTX 4090)
    2. NVIDIA ドライバのバージョン (nvidia-smi の出力全体を貼るのが確実です)
    3. OS のバージョン (winver.exe の値)
    4. 起動に使うコマンド (そのまま)
       ※ cmd で「'shifter.exe' は、内部または外部コマンド、...」となる場合は、
          展開したフォルダで .\shifter.exe と指定してください (上の「起動の例」参照)
    5. 使ったモデル (リポジトリ ID またはファイル名)
    6. 結果 (動いた / 動かなかった) と、エラーのログ全文
  Issues には "Windows: 動作報告" 用のテンプレートを用意してあります。
