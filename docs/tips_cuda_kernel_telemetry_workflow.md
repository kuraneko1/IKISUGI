# CUDA LLM 推論エンジン最適化のための「再現可能な全カーネル起動回数・時間テレメトリー」手法

最適化に着手する前に、**MTP（投機デコード）OFF・温度 0（完全決定論 greedy argmax）**・**同一クエリ・同一生成トークン数** の条件で、**Prefill と Decode を完全分離**して全カーネルの起動回数（Calls）と合計時間（Total ms）を取得・比較する手順の備忘録。

---

## なぜこの手順が効くのか

1. **粗いステージ計測だけでは見落とすボトルネックが見える**
   - 例: Top-2048 の Q8_0 KV 読み込み（1.18 MB/層、V100 理論 1.36 μs）が `111.8 μs/call`（理論の **82倍**）かかっていたことや、`gated_norm` と `quantize_q8_1` だけで **1トークンあたり 435 回（全起動回数の 41.8%）** 起動していた事実が即座に判明する。
2. **「`max-new=1`」と「`max-new=N+1`」の CSV 差分でコード改変ゼロ分離**
   - Run 1（`--max-new 1`）でモデルロード `HtoD` を除外すれば **純粋な Prefill 全カーネル** が取れる。
   - Run 2（`--max-new 65`）から Run 1 の `(Calls, Total_ms)` をカーネル名ごとに減算すれば、**純粋な Decode 64トークン分の全カーネル**（`Calls/tok`, `ms/tok`, `Avg us`, `Share%`）が 100% 正確に分離できる。
3. **CUDA Graph との付き合い方**
   - `nvprof` で個別カーネル起動回数を正確に記録するため Run 2 は `--profile`（グラフ無効）で計測し、別途 Run 3 で本番 CUDA Graph の壁時計時間（ms/tok）とトークン一致率を確認する。

---

## 再現コマンド（1コマンド実行）

```bash
# Z170 Pc (V100 32GB) 上で実行（1Mサーバー起動中なら先に停止してVRAMを空ける）
cd /home/ryu/Strata
./scripts/gigachat4_kernel_telemetry.sh 10240 64 /tmp/telemetry_after.md
```

### ベースラインとの比較チェック項目
- **Prefill**: `Total Launches`、`Total GPU ms`、上位5カーネルの `ms` と `Share%`
- **Decode**: `Launches/tok`（ベースライン: `1,041.0 回/tok`）、`GPU ms/tok`（`8.076 ms/tok`）、本番 CUDA Graph 実測（`8.42 ms/tok = 118.79 tok/s`）
- **完全再現性**: `--no-mtp`（温度0）で生成トークン列が最適化前後で一致することを確認

---

## GitHub Secret Gist（プライベート Tips）への投稿コマンド

`gh auth login` 後に以下を実行すると、プライベート（Secret）Gist として GitHub に保存できます：

```bash
gh gist create /home/ryu/Strata/docs/tips_cuda_kernel_telemetry_workflow.md \
  -d "CUDA LLM Engine Reproducible Per-Kernel Telemetry (Prefill/Decode Diff)"
```
