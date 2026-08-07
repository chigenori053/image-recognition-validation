# image-recognition-validation — 設計案 v0.1

ReasonScript Base（`tensor.*` 標準関数のみ）で画像認識モデルを構築し、
「ReasonScript で深層学習モデルを組むとはどういう体験か」を検証するための設計。

- 対象ランタイム: **ReasonScript 0.5.4.4**（`~/.reasonscript/current`）
- 位置づけ: 実用モデルではなく **言語の実力・限界・体験を測るテストモデル**
- 作成日: 2026-08-05

---

## 1. 目的

| # | 検証したいこと | 測り方 |
|---|---|---|
| G1 | 学習（順伝播＋逆伝播＋更新）が ReasonScript 内で完結するか | `.rsn` だけで学習し、精度が上がることを示す |
| G2 | 言語表現力の限界はどこか | 書けなかった演算・回避策を全部記録する |
| G3 | 決定性・再現性・トレーサビリティの実利 | 同一入力で bit 単位一致、`trace` / `tensor_metadata` の中身を評価 |
| G4 | Python 実装と数値一致するか | NumPy 参照実装と loss / accuracy を突き合わせ |
| G5 | 開発体験（DX）のコスト | 記述量・デバッグ性・エラーメッセージの質を定性記録 |

**非目標**: SOTA 精度、大規模データ、GPU、実用推論サービス。

---

## 2. 事前検証で確定した事実（実測済み・本設計の根拠）

設計前に実機プローブを実行し、以下を確認済み。設計はすべてこの事実に従う。

### 2.1 使える `tensor.*` プリミティブ（0.5.4.4 全量）

| カテゴリ | 関数 |
|---|---|
| creation | `create` `zeros` `ones` `full` |
| inspection | `shape` `rank` `size` `dtype` `dimension` |
| shape | `reshape` `flatten` `transpose` `squeeze` `unsqueeze` `concat` `stack` |
| broadcast | `add` `subtract` `multiply` `divide` `power` `maximum` `minimum` `equal` `not_equal` `greater` `greater_equal` `less` `less_equal` |
| elementwise | `negate` `abs` `exp` `log` `sqrt` |
| reduction | `sum` `mean` `min` `max` `argmax` `argmin` |
| linear algebra | `dot` `matmul` `norm` |
| inference | `relu` `softmax` `linear` |
| conversion | `cast` `to_array` `scalar` |

**無いもの（重要）**: `conv2d` / `pool` / 自動微分 / 乱数 / スライス・`gather` / `pad` / ファイル入出力。
→ 逆伝播は**手書き**、畳み込みは**書けない**（回避策は §5.3）、データは**リテラル埋め込み**しか経路が無い。

### 2.2 実測プローブ結果

| # | 検証 | 結果 |
|---|---|---|
| P-1 | `while` ループ内でテンソルを再代入して勾配降下 | **成功**（重みが更新される） |
| P-2 | `while` ループ内に 20×20=400 要素のテンソル | **失敗** `TSF-020` |
| P-3 | `while` ループ内に 20×10=200 要素のテンソル | **成功** |
| P-4 | ループ無しで 64×64 入力 + 64×10 重みの勾配 1 ステップ | **成功** (0.9s, loss=2.482) |
| P-5 | 2 層 MLP・手書き逆伝播・30 エポック**ループ展開**、60 サンプル×16 次元×4 クラス | **成功** 学習精度 1.0 / 2.0s |
| P-6 | 複数 `calculation` の同時評価 | **成功** `runtime_result.calculations` に名前別で全結果 |

### 2.3 最大の制約：**256 要素の materialization 上限**

`TensorPolicy.inline_elements = 256`。これを超えたテンソルが**実体化**されると `TSF-020`（fatal）で停止する。
実体化が起きるのは次の 2 箇所（P-2/P-3 で切り分け済み）:

1. **`while` ループ本体のスコープに生きている全テンソル変数**（ループ外で定義してループ内で読むだけでも対象）
2. **`result` に代入された値**

逆に言えば、**ループを使わなければ**テンソルは 1000 万要素・256 MB まで自由（P-4 で 4096 要素を確認）。
→ この一点が実行アーキテクチャの選択を決定する。

### 2.4 出力チャネル

`reason run <src.rsn> --json` の返り値:

- `runtime_result.calculations` … `calculation` 名 → 結果値（各 ≤256 要素）
- `runtime_result.tensor_metadata` … 全テンソルの `tensor_id` / `shape` / `dtype` / `lifecycle`
- `trace` … 全 `tensor.*` 呼び出しの入出力・`step_id`・`lowered_operations`
- `knowledge` / `artifacts.execution_plan` … 推論経路と実行計画
- `diagnostics` … `TSF-*` 診断

学習ログ・証跡はここから取得する（別途ログ出力の仕組みは不要）。

---

## 3. 実行アーキテクチャの選択

| モード | 構造 | モデル規模 | 評価 |
|---|---|---|---|
| A: `while` ループ学習 | `.rsn` 内で完結・エポックループも言語内 | **全テンソル ≤256 要素**（例: 16入力→12隠れ→4クラス、バッチ16） | 言語らしいが極小モデルしか組めない |
| **A′: ループ展開学習（採用）** | エポックを Python で**ソース生成**して展開、学習自体は `.rsn` 内で完結 | 制約は `result` のみ。8×8=64 入力→32 隠れ→10 クラスが可能 | **G1 を満たしつつ実用サイズ**。P-5 で実証済み |
| B: Python がエポックを回す | 1 ステップだけ `.rsn`、重みを Python が戻す | 無制限 | `reason run` 起動コストが毎エポック発生。solar-system と同じ「数値権威」パターン |

**採用**: **A′ を主軸**、**A を最小構成で併走**（言語内ループの体験も測るため）、**B は §7 P4 の比較対象**として同一データで 1 回だけ実施。
3 モードを同一データ・同一初期重みで走らせ、数値一致と所要時間を比較することが G1〜G5 の中心証拠になる。

---

## 4. データセット設計

外部データセットに依存しない **自己生成 8×8 グレースケール数字** を使う（sklearn 未導入、再現性を最優先）。

- 手書きテンプレート: 数字 `0`–`9` の 8×8 ビットマップを本リポジトリに直書き（`data/glyphs.json`）
- 拡張: 決定的シード（`seed=20260805`）で ±1px シフト・回転無し・ガウスノイズ σ=0.15 を付与
- 規模: **train 200 / test 60**、10 クラス
- 正規化: `[0,1]` に線形スケール、`f64`
- 出力: `data/dataset.json`（`X_train` 200×64, `y_train`, `X_test`, `y_test`）＋ `data/dataset.sha256`
- PNG も併せて `data/png/` に書き出し、**画像の SHA-256 を provenance に記録**（Vision Runtime の観測契約に合わせるため）

段階的縮小オプション（モード A 用）: 2×2 平均プーリングで 4×4=16 次元・4 クラス（`0,1,2,3`）に縮約。

---

## 5. モデル設計

### 5.1 構成（モード A′ 主モデル）

```
input x: [N, 64]
  h_pre = x @ W1          W1: [64, 32]
  h     = relu(h_pre)
  logits = h @ W2 + b2    W2: [32, 10], b2: [10]
  probs  = softmax(logits, -1)
loss = -mean(sum(y * log(probs), axis=1))     # categorical cross-entropy
```

初期重み: He 初期化を **Python 側で決定的に生成**（言語に乱数が無いため）してリテラル埋め込み。
これ自体が「ReasonScript に乱数が無い」という G2 の発見の記録対象。

### 5.2 手書き逆伝播（すべて既存プリミティブで表現可能・P-5 で実証）

| 数式 | ReasonScript 表現 |
|---|---|
| `dLogits = (probs - y) / N` | `tensor.divide(tensor.subtract(probs, y), N)` |
| `dW2 = hᵀ @ dLogits` | `tensor.matmul(tensor.transpose(h), d_logits)` |
| `dh = dLogits @ W2ᵀ` | `tensor.matmul(d_logits, tensor.transpose(v))` |
| `mask = 1[h_pre > 0]` | `tensor.cast(tensor.greater(h_pre, zero), "f64")` |
| `dPre = dh * mask` | `tensor.multiply(d_h, mask)` |
| `dW1 = xᵀ @ dPre` | `tensor.matmul(tensor.transpose(x), d_pre)` |
| `W ← W - lr·dW` | `tensor.subtract(w, tensor.multiply(g1, lr))` |

最適化は **素の SGD（全バッチ）**。モーメンタム/Adam は P3 の任意課題。

### 5.3 畳み込みをどう扱うか（G2 の核心）

`conv2d` もスライスも無いため、CNN は**言語だけでは書けない**。
妥当な回避策は **im2col を前処理側（Python）で行い、畳み込みを `matmul` に落とす**こと:

```
im2col(8×8, 3×3, stride 1) -> [36, 9]  →  conv = im2col @ kernel([9, K])
```

`36×9 = 324` 要素なのでループ内では不可、**A′ なら可**。
ただし「畳み込みの空間構造を言語が表現していない（ただの行列積になっている）」という事実こそが検証結果であり、
P3 の任意課題として実施し、**成功しても『言語が畳み込みを表現できた』とは記録しない**。

### 5.4 評価指標

`.rsn` 内で算出（`result` はスカラーなので上限に触れない）:

- `TrainAccuracy` / `TestAccuracy` … `argmax` → `equal` → `cast` → `mean`
- `TestLoss` … cross-entropy
- クラス別の混同行列は 10×10=100 要素で上限内 → `calculation ConfusionMatrix` として直接出力可能

---

## 6. ディレクトリ構成

```
image-recognition-validation/
├── README.md
├── reason.toml                     # reason init 由来、entry = src/main.rsn
├── docs/
│   ├── design.md                   # 本書
│   ├── findings.md                 # G2/G5 の発見ログ（実装中に随時追記）
│   └── validation_report.md        # 最終レポート
├── data/
│   ├── glyphs.json                 # 8×8 テンプレート（手書き）
│   ├── dataset.json                # 生成データ本体
│   ├── dataset.sha256
│   └── png/                        # 可視化・provenance 用
├── src/
│   ├── main.rsn                    # モード A′ 本体（生成物）
│   ├── model_kernel.rsn            # モード A（言語内 while ループ・小モデル）
│   └── step_kernel.rsn             # モード B（1 ステップのみ）
├── templates/
│   └── unrolled_training.rsn.tmpl  # A′ のソース生成テンプレート
├── scripts/
│   ├── build_dataset.py            # 画像生成 + 正規化 + ハッシュ
│   ├── generate_rsn.py             # データ/初期重みを .rsn にコード生成
│   ├── run_training.py             # reason run 実行 + 結果回収
│   ├── reference_numpy.py          # NumPy 参照実装（G4）
│   └── validate.py                 # 全ゲート判定
├── artifacts/
│   ├── run-a/  run-aprime/  run-b/ # モード別 runtime_result / trace
│   └── determinism/                # 2 回実行の差分検査
├── objects/                        # .ruo（学習済みモデル + 予測の RUO 化）
└── tests/
    └── kernel_test.rsn
```

`reason init image-recognition-validation` でひな形を作り、上記を追加する。

---

## 7. フェーズ計画と受け入れ基準

| Phase | 内容 | 受け入れ基準 |
|---|---|---|
| **P0** 基盤 | `reason init`、データ生成、`.sha256` 固定、NumPy 参照実装 | `dataset.json` が 2 回生成で bit 一致。参照実装が test accuracy ≥ 0.90 |
| **P1** モード A（言語内ループ） | 16 次元・4 クラス・`while` 学習 | `reason run` が `ok:true`、学習精度が初期値より有意に改善。`TSF-020` を出さない構成であることを明記 |
| **P2** モード A′（主モデル） | 64 次元・10 クラス・30–50 エポック展開 | test accuracy ≥ 0.85。NumPy 参照と loss の相対誤差 < 1e-9 |
| **P3** 検証・証跡 | 決定性・トレース・RUO 化 | 同一ソース 2 回実行で `runtime_result` が完全一致。`trace` から全 `tensor.*` 呼び出しを再構成可能。`objects/model.ruo` が `reason reasonunit-file verify` を通る |
| **P4** 比較・レポート | モード B 実施、3 モード比較、`findings.md` 完成 | 3 モードの数値一致（≤1e-9）と所要時間表。G1〜G5 に各々結論が書かれている |
| **P3-opt** 任意 | im2col+matmul 擬似畳み込み | 動作したかどうかに関わらず §5.3 の但し書き付きで記録 |

---

## 8. 実行フロー

```bash
# データ生成
python3 scripts/build_dataset.py

# モード A' のソース生成（データと初期重みをリテラル化）
python3 scripts/generate_rsn.py --mode aprime --epochs 40 --lr 0.3

# 学習＝実行
reason run src/main.rsn --json > artifacts/run-aprime/runtime_result.json

# 参照実装との突き合わせ・全ゲート判定
python3 scripts/validate.py
```

`reason build` は `reason.toml` 経由のビルド用。数値評価は `reason run <file> --json`（ファイル指定形式でないと `runtime_result` が返らない点は実測済み・注意）。

---

## 9. リスクと対策

| リスク | 影響 | 対策 |
|---|---|---|
| `TSF-020`（256 要素上限）に踏む | fatal 停止 | ループを使う箇所は事前に要素数を静的計算。`generate_rsn.py` に**生成前アサーション**を入れる |
| 生成 `.rsn` が巨大化 | 可読性・ビルド時間 | P-5 実測で 30 エポック・31 KB / 2.0s。50 エポック・64 次元でも 数百 KB 程度と見積。上限 2 MB をゲートに |
| 重みを `.rsn` から取り出せない（`result` 256 要素上限） | 学習済みモデルを保存できない | 重みは**シャード分割した複数 `calculation`** で出力（P-6 で実現性確認済み）。または「Python が同じ重みを計算し、ReasonScript が一致を検証する」権威パターンに切替 |
| 数値差（f64 演算順序） | G4 が不合格に見える | 参照実装も同じ演算順序で書く。許容誤差 1e-9 を明示 |
| 乱数が言語に無い | 初期化・シャッフルが言語外 | 言語外である事実を findings に記録。値は固定リテラルで完全再現 |

---

## 10. 体験検証の観測項目（G5）

実装中に `docs/findings.md` へ随時記録する:

- 1 エポック分の逆伝播を書くのに必要な行数と、PyTorch 等との比
- エラーメッセージ（`TSF-*`）が原因箇所を特定できたか、行番号が出るか（現状 `source_ref.line` は `null` を確認済み）
- 型注釈・`struct`・`fn` が ML コードでどれだけ効いたか
- `trace` / `knowledge` / `execution_plan` が「学習の説明可能性」に実際に寄与したか
- ループ 256 要素制限に何回ぶつかったか、その都度の回避コスト

---

## 11. 決定事項（2026-08-05 確定）

1. **データセット**: 自己生成 8×8 数字（外部依存ゼロ・bit 単位で再現可能）。MNIST 等の実画像は使わない。
2. **スコープ**: **第一弾は P0–P2**（データ生成・NumPy 参照・モード A・モード A′ の学習成立）まで。
   P3（決定性/RUO 化）・P4（3 モード比較・最終レポート）は第一弾の結果を見てから判断する。
   → モード B は第一弾のスコープ外。`src/step_kernel.rsn` と `artifacts/run-b/` は P4 着手時に追加する。
3. **モデル保存**: **検証権威パターン**を採用。重みの正本は Python 側（`artifacts/run-*/weights.json`）が保持し、
   ReasonScript は学習を実行して loss / accuracy を算出する数値権威として使う。
   `result` 256 要素上限を回避するための重みシャード出力は**実装しない**（§9 のリスクは本決定で解消）。
   ただし「言語から学習済み重みを取り出す正規手段が無い」ことは G2 の発見として `findings.md` に記録する。

### 第一弾の成果物

- `data/` 一式（`glyphs.json` / `dataset.json` / `dataset.sha256` / `png/`）
- `scripts/build_dataset.py` / `generate_rsn.py` / `run_training.py` / `reference_numpy.py` / `validate.py`
- `src/model_kernel.rsn`（モード A）、`src/main.rsn`（モード A′・生成物）
- `artifacts/run-a/` `artifacts/run-aprime/` の `runtime_result.json`
- `docs/findings.md`（G2 / G5 の随時記録）
