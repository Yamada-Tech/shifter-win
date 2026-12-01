---
name: Windows: 動作報告 / Windows report
about: Report whether the Windows build ran on your machine (unofficial port)
labels: windows
---

<!--
Windows 向けのビルドは非公式ポートです。動いた・動かなかったに関わらず、
このテンプレートの項目をすべて記入して報告してください。
This build is an unofficial Windows port. Please fill in every field below,
whether or not it worked.
-->

## GPU 名 / GPU

<!-- 例: NVIDIA GeForce RTX 4090 -->

## nvidia-smi の出力

```
（nvidia-smi の出力をそのまま貼ってください。ドライバのバージョンと CUDA Version が確認できます）
```

## OS のバージョン

<!-- winver.exe の値。例: Windows 11 Pro 10.0.26340 -->

## 起動に使ったコマンド

```
（shifter.exe serve ... のコマンドをそのまま貼ってください）
```

## 使ったモデル

<!-- 例: hif1000/Qwen3.8-27B-SQ2-GGUF、またはローカルの GGUF ファイル名 -->

## 結果

- [ ] 動いた（サーバが起動し、生成できた）
- [ ] 動かなかった

## エラーのログ / Logs

<!--
サーバの出力全体を貼ってください。リダイレクトしている場合は次を貼ります:
  python\python.exe -m shifter.cli serve <model> 2> serve.err.txt
-->

```

```

## 補足 / Notes

<!-- 試したオプション (--context-size, --parallel, --speculative none など) や、
既に試した回避策があれば書いてください。認証情報や個人的なデータは貼らないでください。 -->
