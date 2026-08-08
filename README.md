# image-recognition-validation

ReasonScript 0.5.4.5 の `tensor.*` 標準関数（自動微分・ファイル I/O を含む）だけで
画像認識モデル（8×8 数字分類）を構築し、「ReasonScript で深層学習モデルを組むとはどういう体験か」
を検証するテストプロジェクト。

設計の全体像は [docs/design.md](docs/design.md)（現行版 v0.2）、
0.5.4.4 時点の旧設計は [docs/design_v0_1.md](docs/design_v0_1.md)、
実装中に見つかった言語の制約・DX の記録は [docs/findings.md](docs/findings.md) を参照。

## 現在のスコープ: N0–N5 完了

- **N0**: `.rstensor` へのデータ移行、実行エントリを `train.rsn`（リポジトリ直下）へ移動
- **N1**: 手書き逆伝播を `tensor.grad`（reverse-mode automatic differentiation）に置き換え
- **N2**: `random_permutation` によるミニバッチ SGD、`tensor.save` によるチェックポイント保存・読み直し検証
- **N3**: CNN トラック（`train_cnn.rsn`）— `conv2d`/`max_pool2d` を使う2層目のモデル（D5 撤回）
- **N5**: 実験 CLI（`scripts/cli.py`）— データ規模・エポック数・アーキテクチャを振るスケールスイープと、
  文献値との比較レポート

2 層 MLP（64→32→10、200 train / 60 test）と、`conv2d`(8ch,3×3,pad=1)→relu→`max_pool2d`(2×2)→linear の
CNN（`train_cnn.rsn`）の2トラック。N1 の `Train` は全バッチ SGD・35 エポック、
N2 の `TrainMinibatch` はミニバッチ SGD（バッチ40・5バッチ/エポック・10エポック）で独立に学習する。
0.5.4.4 時点は手書き逆伝播でモード A（`while` ループ内学習）とモード A'（エポック展開）に
分かれていたが、0.5.4.4→0.5.4.5 で言語制約の大半が解消され、`train.rsn` 1本に統合された
（経緯は design.md v0.2 参照）。

## 実行方法

```bash
# 1. データセット生成(決定的・再実行で bit 一致)
python3 scripts/build_dataset.py

# 2. NumPy 参照実装(学習権威)
python3 scripts/reference_numpy.py

# 3. データ/初期重みを .rstensor へエクスポート
python3 scripts/export_tensors.py

# 4. 学習(autograd + while ループ、.rstensor を読み書き)
reason run train.rsn --json --allow-read --allow-write > artifacts/run-n/runtime_result.json

# 5. CNN の学習(train_cnn.rsn。事前に export_tensors.py --target cnn が必要)
python3 scripts/export_tensors.py --target cnn
reason run train_cnn.rsn --json --allow-read --allow-write > artifacts/run-n-cnn/runtime_result.json

# 6. 全ゲート判定(決定性・精度・NumPy との数値一致・autograd/手書き勾配の整合性)
python3 scripts/validate.py
```

### 実験 CLI（スケールスイープ）

```bash
# データ規模・エポック数・アーキテクチャ(mlp/cnn)を振って学習量を比較する
python3 scripts/cli.py sweep --arch mlp,cnn --train-per-class 10,20,50 --epochs 5,10,35 --dry-run
python3 scripts/cli.py sweep --arch mlp,cnn --train-per-class 10,20,50 --epochs 5,10,35 --out artifacts/experiments/my_sweep.jsonl
python3 scripts/cli.py report --in artifacts/experiments/my_sweep.jsonl --include-literature
```

`sweep` は言語仕様上の上限（`RT-LOOP-001`、下記参照）に抵触する設定を実行前に reject し、
`TSF-*`/`AD-*` などの実行時診断は「見つかった言語の限界」として記録する（ハーネスのクラッシュではない）。

### 1枚の画像を推論する

学習済みチェックポイント（`artifacts/run-n/*_final.rstensor`、上記の学習ステップで生成済みのもの）を使って、
任意の1枚の画像を分類する。`predict.rsn`（MLP）/ `predict_cnn.rsn`（CNN）が推論本体、
`scripts/cli.py predict` が画像を 8×8 グレースケールに変換して `.rstensor` 化する部分を担う。

```bash
python3 scripts/cli.py predict --image data/png/test_7_004.png --arch mlp
# predicted digit: 7  (confidence 0.9571)
# probabilities: 0=0.0059, 1=0.0037, ..., 7=0.9571, ...

python3 scripts/cli.py predict --image data/png/test_7_004.png --arch cnn
```

画像は白いストローク・黒背景（このプロジェクトの自己生成データと同じ規約）を想定。
黒インク・白紙の写真を使う場合は `--invert` を付ける。


## 結果（直近実行）

| 指標 | `Train`（N1・全バッチ） | `TrainMinibatch`（N2・ミニバッチ） |
|---|---|---|
| 構成 | 64次元→32→10クラス、200 train / 60 test | 同左 |
| 学習方法 | `tensor.grad` autograd、35 エポック全バッチ | `tensor.grad` autograd、バッチ40・5バッチ×10エポック（計50更新） |
| baseline → trained accuracy | 11.7% → **100%** | 11.7% → **100%** |
| NumPy 参照との数値一致 | train/test loss とも相対誤差 **< 1e-9**（実測 ~1e-16。bit 一致ではない — 下記参照） | 比較対象なし（design.md N2 参照） |
| チェックポイント | `tensor.save` → `artifacts/run-n/*_final.rstensor` | `tensor.save` → `artifacts/run-n/*_final_minibatch.rstensor`。`CheckpointReplay` calculation で読み直し推論が学習時 accuracy と完全一致することを検証済み |

autograd vs 手書き逆伝播の勾配差（1エポック目）: 最大 **1.3e-16**（1 ULP 相当、`GradientParityCheck`）。
同一シードで `train.rsn` を 2 回実行した場合、全 `calculations`（`TrainMinibatch`/`CheckpointReplay` 含む）が bit 一致。

### CNN（N3・`train_cnn.rsn`）

| 指標 | 値 |
|---|---|
| 構成 | `[N,1,8,8]` → conv2d(8ch,3×3,pad=1) → relu → max_pool2d(2×2) → `[N,8,4,4]` → linear(128→10) |
| 学習方法 | `tensor.grad` autograd、20 エポック全バッチ |
| baseline → trained accuracy | 13.3% → **100%** |
| forward pass の正しさ | 未学習時の test accuracy が NumPy forward-only 参照実装と**完全一致**（配線バグが無いことの直接証拠） |
| 勾配の正しさ | 有限差分チェック、`conv_w`/`linear_w`/`linear_b` は相対誤差 ~1e-9〜1e-10。`conv_b` のみ 1e-4〜1.4e-2 と箇所依存でばらつく（ReLU のキンクが原因、配線バグではない — 詳細は findings.md） |

`python3 scripts/validate.py` の全 20 ゲートが PASS。

**0.5.4.4 版との違い**: 0.5.4.4 の手書き逆伝播版は NumPy 参照と loss が **bit 単位で完全一致**
（相対誤差 0）していた。autograd 版は演算の内部順序が異なるため bit 一致はしないが、
相対誤差は 1e-9 の許容を大きく下回る 1e-16 オーダーに収まっている。
0.5.4.4 の結果は [artifacts/baseline-0.5.4.4/](artifacts/baseline-0.5.4.4/) に凍結保存済み。

## 重要な制約（詳細は findings.md）

0.5.4.4 → 0.5.4.5 で下記はすべて解消された（`while` 内 256 要素上限、生存テンソル 1000 個上限、
指数表記リテラル拒否、自動微分・乱数・畳み込み・スライス・ファイル I/O の不在）。
現在も残る制約:

- `result` に代入する値は今も 256 要素上限（`TSF-020`）。大きい値は `tensor.save` で書き出す
- サーフェス言語に `None`/null リテラルとキーワード引数が無く、省略可能引数を後ろだけ指定できない
  （`conv2d` の bias は省略できず、明示的にゼロテンソルを渡す必要がある）
- ファイルパスの resource root は実行する `.rsn` 自身のディレクトリ。`..` は拒否される
  （生成する `.rsn` はリポジトリ直下にフラット配置するしかない — 詳細は design.md N5）
- `while` ループは1回の進入につき最大 10,000 反復（`RT-LOOP-001`、上書き不可）
- `conv2d`/`max_pool2d` は非ベクトル化（Python ネストループ）実装で、同規模の MLP より約15倍遅い

## モデル保存方針

学習済み重みの正本は ReasonScript 側が `tensor.save` で `artifacts/run-n/*.rstensor` として
書き出す（0.5.4.4 時点は 256 要素上限のため実装できず、Python 側を正本とする「検証権威パターン」
だったが、`tensor.save`/`tensor.load` の実装により撤回した）。
