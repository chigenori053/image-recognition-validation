# image-recognition-validation — 設計案 v0.2（ReasonScript 0.5.4.5 移行）

ReasonScript 0.5.4.5 の **Tensor Training Foundation v0.2** によって、v0.1 設計の前提だった
言語制約のほぼ全てが解消された。本書はその新しい前提のもとで実装をどう作り直すかを定める。

- 対象ランタイム: **ReasonScript 0.5.4.5**（`~/.reasonscript/current`）
- 前版: [`design_v0_1.md`](design_v0_1.md)（0.5.4.4 前提。歴史的記録として保全）
- 作成日: 2026-08-07

---

## 0. この版の位置づけ

v0.1 の設計判断の大半は「言語にこれが無いから、こう迂回する」という形をしていた。
0.5.4.5 でその「無いもの」が実装されたため、**迂回策そのものが不要になった**。

v0.1 の目的 G1〜G5 は変更しない。変わるのは**達成手段**であり、
「制約下で何とかする設計」から「言語が本来意図した書き方をする設計」への移行である。

v0.1 で記録した制約（`findings.md` の F1–F5）は**削除せず**、
「0.5.4.4 時点の記録」として残したうえで解消状況を追記する（後述 §6 N4）。
このプロジェクトは言語の実力を測る検証プロジェクトであり、
**制約があった事実とそれが解消された事実の両方が成果物**であるため。

---

## 1. 前提の変更（0.5.4.5 実機実測）

すべて installed 0.5.4.5 に対してプローブを実行して確認済み。

| v0.1 の制約 | 0.5.4.5 での状態 | 実測 |
|---|---|---|
| **F1** `while` 内 256 要素上限（`TSF-020`） | **解消** | 200×64=12800 要素を `while` 内で 50 反復 + autograd → `ok:true` / 2.6s |
| **F2** 生存テンソル 1000 個上限（`TSF-013`） | **解消** | 上記実行後の `tensor_metadata` が **0 件**（到達不能テンソルを解放） |
| **F3** 指数表記リテラル不可 | **解消** | `let tiny = 7.9e-05` がパースされる |
| **F4** 自動微分が無い | **解消** | `tensor.parameter` / `detach` / `requires_grad` / `grad` |
| **F4** 乱数が無い | **解消** | `random_uniform` / `random_normal` / `random_bernoulli` / `random_permutation`（ステートレス・seed と stream で決定） |
| **F4** 畳み込み・プーリングが無い | **解消** | `conv2d`(NCHW/OIHW) / `max_pool2d` / `avg_pool2d` |
| **F4** スライス・`gather` が無い | **解消** | `slice` / `narrow` / `gather` |
| **F4** ファイル I/O が無い | **解消** | `.rstensor` profile + `tensor.load` / `tensor.save`、`reason tensor import\|inspect\|verify` |
| **G5** 診断に行番号が出ない | **解消** | trace の `source_ref` に `{line, column}`、`TIO-*` 診断にも `source_location` |

**回帰なし**: 既存の `src/main.rsn`（0.5.4.4 で生成した 423KB のモード A′）を 0.5.4.5 でそのまま実行し、
`calculations` が旧 `artifacts/run-aprime/runtime_result.json` と**完全一致**（`BaselineAccuracy` 0.125 /
`TrainAndEvaluate` 1.0、14.2s）。移行は段階的に行える。

---

## 2. 残っている制約（新しい設計はこれに従う）

0.5.4.5 でも解消されていない、または新たに判明した制約。

### C1. `result` は今も 256 要素上限

`tensor.random_normal([64, 32])` を `result` に代入すると `TSF-020 Tensor exceeds to_array policy`（fatal）。
`TensorPolicy.inline_elements = 256` は据え置きで、**`result` の実体化のみが対象**（`while` ループは対象外になった）。
→ 学習済み重みの取り出しは `tensor.save` が正規経路（§3 D6）。

### C2. サーフェス言語に `None` / null リテラルが無い

`tensor.conv2d(x, k, None, [1,1], [1,1], [1,1], 1)` は `CAL-020 undefined variable: None` になる。
サーフェス言語にキーワード引数も無いため、**省略可能引数を飛ばして後ろだけ指定できない**。
→ bias 等は実テンソルを明示的に渡す（`tensor.zeros([out_channels], "f64")` など）。

### C3. ファイルパスの resource root は「実行する `.rsn` 自身のディレクトリ」

- サブディレクトリは可（`"data/x.rstensor"` は通る）
- `..` は `TIO-002 unsafe Tensor path`（fatal）で拒否
- `tensor.save` は親ディレクトリを自動生成し、receipt（`profile` / `checksum` / `byte_size` / `path`）を返す。
  receipt は小さいので `result` に載せられる
- 読みは `--allow-read`、書きは `--allow-write` が必要（`reason run <file> --json --allow-read --allow-write`）

### C4. autograd と手書き逆伝播は bit 一致しない

同一入力に対し、autograd 経路と v0.1 の解析的 `(probs - y)/N` 経路の勾配を比較すると
**最大差 5.55e-17**（≒1 ULP）。演算順序が異なるため bit 一致はしない。

→ **これは受け入れ基準に直接影響する。** README の「NumPy 参照との相対誤差 **0**（bit 一致）」という
現在の成果表示は、autograd 移行後は成立しない。N1 のゲートは相対誤差ベース（< 1e-9）に置き換える（§6）。

### C5. その他のポリシー上限

`max_autograd_nodes = 100_000`（`AD-005`）、`max_saved_tensor_bytes = 512MB`、
`max_artifact_bytes = 256MB`、`max_live_tensors = 1000`（GC が効くようになったため実質的な天井ではなくなった）。

---

## 3. 設計決定

| # | 決定 | 根拠 |
|---|---|---|
| **D1** | モード A / A′ の二本立てを**廃止**し、`while` ループで書かれた単一の手書き `.rsn`（モード N）に一本化 | A と A′ は F1/F2 を回避するためだけの分岐だった。両方解消したので存在理由が消えた |
| **D2** | **実行エントリをリポジトリ直下 `train.rsn` に移す**。`reason.toml` の `entry` も変更 | C3。resource root がリポジトリ root になり、`data/` の読みと `artifacts/` への書きが両方素直に通る |
| **D3** | 手書き逆伝播を **autograd** に置き換える | F4 解消。v0.1 §5.2 の 16 行の連鎖律展開が丸ごと不要になる |
| **D4** | データ経路を**リテラル埋め込みから `.rstensor`** に変更。コード生成層（`generate_rsn.py` / `generate_mode_a.py`）を廃止 | F4 解消。423KB / 620 行の生成物が数十行の手書きソースになる |
| **D5** | スコープは **MLP（トラック1）のみ**。CNN は本版のスコープ外 | ユーザー決定。まず「autograd に置き換えても数値が変わらない」ことを証明する回帰安全網を確立する |
| **D6** | v0.1 §11-3 の「検証権威パターン」を**撤回**。学習済み重みの正本を ReasonScript 側が `.rstensor` で持つ | C1 の回避策として採用した決定だったが、`tensor.save` が正規経路として実装された |
| **D7** | ミニバッチ SGD を導入（`random_permutation` → `narrow` → `gather`） | F4 解消。全バッチ SGD 縛りが外れた |

### D5 の補足：スコープ外にするもの

- **CNN（`conv2d` / pooling を使うモデル）**。ただし v0.1 §5.3 の
  「畳み込みは言語だけでは書けない。成功しても『言語が畳み込みを表現できた』とは記録しない」という
  但し書きは**事実として誤りになった**ため、`findings.md` で撤回を記録する（実装はしない）。
  torch がローカルに無く、NumPy 参照の conv forward/backward を手書きする必要があるため、
  トラック1 の完了後に別版として判断する。
- モード B（Python がエポックを回す）。v0.1 の時点でもスコープ外。

---

## 4. 新アーキテクチャ

### 4.1 モデル（v0.1 §5.1 から変更なし）

```
input x: [N, 64]
  h_pre  = x @ W1            W1: [64, 32]
  h      = relu(h_pre)
  logits = h @ W2 + b2       W2: [32, 10], b2: [10]
  probs  = softmax(logits, -1)
loss = -mean(sum(y * log(probs), axis=1))
```

**モデル構造を変えないことが重要**。N1 のゲートは「autograd 移行で数値が変わらないこと」なので、
比較対象を同一に保つ。初期重みも既存の `data/init_weights.json` をそのまま使う。

### 4.2 学習ループ（実測で確認したイディオム）

```rsn
let x  = tensor.load("data/x_train.rstensor")
let y  = tensor.load("data/y_train.rstensor")
let w1 = tensor.parameter(tensor.load("data/w1_init.rstensor"))
let w2 = tensor.parameter(tensor.load("data/w2_init.rstensor"))
let b2 = tensor.parameter(tensor.load("data/b2_init.rstensor"))

let epoch = 0
while epoch < 35 {
  let probs = tensor.softmax(tensor.linear(tensor.relu(tensor.matmul(x, w1)), w2, b2), -1)
  let loss  = tensor.negate(tensor.mean(tensor.sum(tensor.multiply(y, tensor.log(probs)), 1)))
  let g     = tensor.grad(loss, [w1, w2, b2])
  w1 = tensor.parameter(tensor.detach(tensor.subtract(w1, tensor.multiply(g[0], 0.3))))
  w2 = tensor.parameter(tensor.detach(tensor.subtract(w2, tensor.multiply(g[1], 0.3))))
  b2 = tensor.parameter(tensor.detach(tensor.subtract(b2, tensor.multiply(g[2], 0.3))))
  epoch = epoch + 1
}
```

要点:

- `tensor.parameter(tensor.detach(...))` で毎反復パラメータを張り直す。これでテープが解放される
  （`tensor.grad` 後に `_grad_nodes` / `_autograd_roots` が空になることを実測で確認）
- `tensor.grad(loss, [...])` は**スカラー浮動小数の loss** を要求する（`AD-001`）。
  勾配はパラメータ順のリストで返り、`g[0]` の形で添字アクセスできる
- **`softmax` → `log` → `sum` → `mean` の経路は autograd を通る**（実測確認済み）。
  v0.1 の loss 式をそのまま書ける

### 4.3 データ経路

```
build_dataset.py  →  data/dataset.json          （既存・変更なし）
                  →  data/init_weights.json     （既存・変更なし）
export_tensors.py →  reason tensor import --from json ...
                  →  data/{x_train,y_train,x_test,y_test,w1_init,w2_init,b2_init}.rstensor
```

`common.py` の `fmt_float()`（F3 回避のための固定小数点変換）は**不要になるので削除**。
`.rstensor` は `reason tensor verify` でチェックサム検証でき、`data/dataset.sha256` と役割が重なるが、
両方残す（前者は実行時の完全性、後者は生成の決定性を担保する別のゲート）。

### 4.4 出力

| 出力 | 経路 |
|---|---|
| train/test の loss・accuracy | `calculation` ごとの `result`（スカラー） |
| 学習済み重み | `tensor.save(w1, "artifacts/run-n/w1.rstensor", true)` |
| 学習の証跡 | `runtime_result.tensor_trace`（`source_ref` に行番号が入るようになった） |

v0.1 F5 の「`result` にならない `tensor.scalar` を trace から拾う」回避策は今も有効だが、
複数 `calculation` で素直に出せるため**そちらに寄せる**。

---

## 5. ディレクトリ構成と実行フロー

```
image-recognition-validation/
├── train.rsn                       # ★ モード N 本体（手書き・実行エントリ）
├── reason.toml                     # entry = "train.rsn" に変更
├── data/
│   ├── dataset.json / init_weights.json / *.sha256   （既存）
│   ├── *.rstensor                  # ★ 生成物（.gitignore 対象）
│   └── png/
├── src/                            # 旧 main.rsn / model_kernel.rsn は削除
├── scripts/
│   ├── build_dataset.py            # 既存・変更なし
│   ├── export_tensors.py           # ★ 新規: json → .rstensor
│   ├── reference_numpy.py          # 既存・変更なし（比較の基準を動かさない）
│   ├── validate.py                 # ★ ゲート更新
│   ├── common.py                   # fmt_float() 削除
│   ├── generate_rsn.py             # ★ 削除
│   └── generate_mode_a.py          # ★ 削除
├── artifacts/
│   ├── baseline-0.5.4.4/           # ★ 移行前の run-a / run-aprime を凍結
│   └── run-n/                      # runtime_result.json + *.rstensor チェックポイント
└── docs/
    ├── design.md                   # 本書（v0.2）
    ├── design_v0_1.md              # 前版（保全）
    └── findings.md                 # F1–F5 を残したまま追記
```

```bash
python3 scripts/build_dataset.py       # 1. データセット生成（決定的）
python3 scripts/export_tensors.py      # 2. .rstensor へエクスポート
python3 scripts/reference_numpy.py     # 3. NumPy 参照実装
reason run train.rsn --json --allow-read --allow-write > artifacts/run-n/runtime_result.json
python3 scripts/validate.py            # 5. 全ゲート判定
```

---

## 6. フェーズ計画と受け入れ基準

| Phase | 内容 | 受け入れ基準 |
|---|---|---|
| **N0** 基盤移行 ✅ | 移行前ベースライン凍結、`.rstensor` 化、`train.rsn` へのエントリ移動（D2） | 旧 `run-a` / `run-aprime` が `artifacts/baseline-0.5.4.4/` に保存済み。全 `.rstensor` が `reason tensor verify` を通る。`.rstensor` → `to_array` が `dataset.json` と値一致 |
| **N1** autograd 移行 ✅ | MLP を autograd + `while` + `tensor.load` で書き直す | `reason run` が `ok:true` かつ診断ゼロ。**NumPy 参照との train/test loss 相対誤差 < 1e-9**（bit 一致ではない — C4）。test accuracy が凍結ベースラインと一致 |
| **N2** ミニバッチ + 保存 ✅ | `random_permutation` によるミニバッチ SGD、`tensor.save` チェックポイント | 同一 seed で 2 回実行し `runtime_result` の `calculations` が bit 一致。保存した `.rstensor` を読み直した推論が学習時の accuracy を再現 |
| **N4** ドキュメント ✅ | `findings.md` 追記、`README.md` 刷新 | F1–F5 の各項に解消状況が追記されている（削除しない）。C1–C5 が新規制約として記録されている。README の「相対誤差 0（bit 一致）」表記が C4 に沿って修正されている |

N3（CNN）は D5 によりスコープ外。

### N2 実施結果（2026-08-08）

`train.rsn` に `Train`（N1・全バッチ）とは独立した `TrainMinibatch` を追加した。
`Train` を変更しなかったのは、N1 の NumPy 参照との相対誤差ゲートが全バッチ学習の軌跡に依存しており、
ミニバッチ化すると比較対象が失われるため（NumPy 側にステートレス乱数の並び替えを複製するコストに見合わない）。

- **構成**: バッチサイズ 40、5 バッチ/エポック、10 エポック（計 50 回更新）、lr 0.5。
  `tensor.random_permutation(200, seed, epoch)` で **エポックごとに異なるがシードに対しては決定的な**
  シャッフルを行う（`stream` 引数にエポック番号を渡す）。`tensor.narrow` でオフセット抽出、`tensor.gather` で
  ミニバッチ化。ネストした `while`（エポック×バッチ）と計算済みオフセット（`b * batch_size`）による
  `narrow` の組み合わせは実機で動作確認済み
- **チェックポイント**: `Train` とは別名（`*_final_minibatch.rstensor`）で保存し、既存の `Train` の
  チェックポイントと衝突しない
- **`CheckpointReplay`**: `TrainMinibatch` の calculation スコープを一切共有せず、保存済み `.rstensor`
  とテストデータだけを読み直して推論する独立した `calculation`。結果は `TrainMinibatch` の
  `test_accuracy`（配列4番目の要素）と**完全一致**（1.0 == 1.0）— 保存・読み直しの往復が忠実であることの実証
- **決定性**: `train.rsn` を 2 回実行し、`TrainMinibatch`/`CheckpointReplay` を含む全 `calculations` が
  bit 一致することを確認（`validate.py` が毎回 1 回の追加ライブ実行で自動検証）
- **実測**: test accuracy 1.0、10 エポックで 2.8秒（単体ベンチマーク）。`Train`（35 エポック全バッチ）より
  総サンプル処理数が少なく高速

### N1 のゲートについて（重要）

v0.1 の最大の成果は「NumPy 参照と **bit 一致**」だった。C4 の通り autograd ではこれが成立しない。
N1 では次の 2 段構えにする:

1. **回帰ゲート**: 凍結ベースライン（0.5.4.4 の手書き逆伝播の結果）と NumPy 参照の bit 一致は
   `artifacts/baseline-0.5.4.4/` に保存されたまま**そのまま検証可能**であり続ける（過去の成果を失わない）
2. **移行ゲート**: 新実装は相対誤差 < 1e-9 で一致すればよい。
   差が 1 ULP 由来であることを示すため、**エポック 1 回だけの勾配を両実装で比較して差が 1e-15 以下**である
   ことも併せてゲートにする（誤差が蓄積由来か実装バグかを切り分けられるようにする）

---

## 7. リスク

| リスク | 影響 | 対策 |
|---|---|---|
| autograd の誤差蓄積が 35 エポックで 1e-9 を超える | N1 が不合格に見える | §6 の 2 段ゲートで 1 ULP 由来と実装バグを切り分ける。超える場合は許容誤差をエポック数に応じて明示的に緩める（緩めた事実を findings に記録） |
| `.rstensor` 化でデータの可読性が落ちる | デバッグしづらい | `dataset.json` を正本として残し、`.rstensor` は派生物（`.gitignore`）として毎回再生成する |
| `train.rsn` を root に置くと `reason.toml` の entry と実行形式が乖離 | 混乱 | `reason.toml` の `entry` を同時に変更し、README の実行手順を単一の形に統一する |
| C2（`None` リテラル無し）を将来 CNN で踏む | 実装が止まる | 本版では conv を使わないため影響なし。findings に先に記録しておく |
| 旧ソース削除で過去の検証が再現できなくなる | 検証プロジェクトとして致命的 | N0 完了時点でこのリポジトリは git 管理下に**なかった**ため、削除前に `artifacts/baseline-0.5.4.4/` への凍結を必須とした。2026-08-07 に GitHub（`chigenori053/image-recognition-validation`、Public）へ push 済みで、このリスクは以後 git 履歴でも二重に保全されている |

---

## 8. 決定事項（2026-08-07 確定）

1. **実行エントリはリポジトリ直下 `train.rsn`**（D2）。resource root をリポジトリ root にする。
2. **スコープはトラック1（MLP）まで**（D5）。CNN は実装せず、v0.1 §5.3 の但し書き撤回のみ記録する。
3. **`findings.md` の F1–F5 は残したまま追記**する。制約があった事実と解消された事実の両方を成果物とする。

---

## 9. N4 完了時点のまとめ（2026-08-08）

N0〜N2 の実装過程で N4 の受け入れ基準（`findings.md` 追記・C1–C5 記録・README 表記修正）は
前倒しで満たされていたため、N4 は独立した作業ではなく状態確認のみで完了した。

- `findings.md`: F1–F5 の元の記述を残したまま、解消状況（0.5.4.5 実測）・C1–C5・N2 の知見を追記済み
- `README.md`: 「相対誤差 0（bit 一致）」の表記を C4 に沿って修正済み。`Train`（N1）/`TrainMinibatch`（N2）の結果表を掲載
- `docs/design.md`（本書）: v0.1 からの決定の経緯・C1–C5・リスクを記録

D5 により CNN（N3）は本版のスコープ外のまま。v0.2（N0–N2、ドキュメント N4）はここで完了とする。
