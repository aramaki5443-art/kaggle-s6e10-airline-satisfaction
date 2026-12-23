# Kaggle Playground S6E10 — 航空会社の乗客満足度予測

乗客アンケートから「満足」と答えたかを当てるコンペで、元の特徴量だけのベースライン(Private LB 0.95910)から、特徴量エンジニアリング・5モデルのスタッキング・公開OOFの導入により **Private LB 0.96239(52位 / 3,748チーム、上位1.4%)** まで伸ばした記録。**不採用にした施策とその判断の根拠**も、各ノートブックに残している。

## プロジェクト概要

| 項目 | 内容 |
|---|---|
| コンペ | [Kaggle Playground Series S6E10「Predicting Airline Satisfaction」](https://www.kaggle.com/competitions/playground-series-s6e10)(2026年10月) |
| 課題 | 乗客の属性・遅延・サービス評価13項目から、満足したかを当てる二値分類 |
| データ | 人工データ。train 699,635行・test 299,844行。満足の割合は約44% |
| 評価指標 | AUC(満足の客を不満の客より上位に並べられたか。1に近いほど良い) |
| 最終手法 | 自分の4モデル+点検に合格した公開OOF 222本のスタッキング(ロジスティック回帰8割+小さいLightGBM2割) |

## アプローチ

### 分析の進め方

EDAで客層ごとの偏りを調べ、LightGBMで特徴量を1つずつ足して判定した。伸びが鈍ったら仕組みの違うモデル(ニューラルネット・TabPFN)を足し、最後に公開OOFを点検して加えた。

主な判断は次の4つ。

- **ブレを測ってから採否の基準を決めた:** fold分割の乱数(seed)を変えるだけで、特徴量の効果が約0.00005揺れた。そこで3つのseedの平均で判定する基準を作った([03](notebooks/03_feature_engineering.ipynb))。
- **単体の強化より、仕組みの違うモデルに時間を使った:** LightGBMの調整で単体は+0.00041伸びたが、RealMLPと混ぜると+0.000046に縮んだ。スタックで重く使われたのは、木と仕組みの違うTabPFN(重み0.42)とRealMLP(0.35)だった([05](notebooks/05_hyperparameter_tuning.ipynb)・[06](notebooks/06_ensemble.ipynb))。
- **公開OOFを点検してから導入した:** 行数・欠損・単体AUCで点検し、124本中1本を除外した。加えるとOOF(+0.00038)とPublic LB(+0.00043)が同じくらい伸びた([07](notebooks/07_public_oof_stacking.ipynb))。
- **最終提出をCVで選んだ:** Public LB(約6万行)では0.0003未満の差を見分けられない。Public LBの順位は513位だったが、Private LBは52位になった。

### 各ノートブックの概要

| No. | ノートブック | 内容 | 主な成果 |
|---|---|---|---|
| 00 | [Baseline](notebooks/00_baseline.ipynb) | 元の特徴量21個を単変量AUCの高い順に足し、ベースラインを決める | Genderを除く20個。OOF 0.95846 |
| 01 | [EDA](notebooks/01_EDA.ipynb) | 2つの仮説(客層の違い・0点の意味)をEDAで確かめる | Personal Travelは評価に関係なく満足率約10%→ゲート特徴量の着想 |
| 02 | [Preprocessing](notebooks/02_preprocessing.ipynb) | 欠損値の扱い、カテゴリ変数の型 | 欠損(0.04%)は補完しない。カテゴリはstr型からcategory型に変換 |
| 03 | [Feature Engineering](notebooks/03_feature_engineering.ipynb) | 採用した13種類の特徴量、採否の基準、不採用168個の一覧、SHAP | OOF 0.95846 → 0.96046 |
| 04 | [Modeling](notebooks/04_modeling.ipynb) | XGBoost・CatBoost・RealMLP・TabPFNを作り、精度と予測の似かたを比べる | 0.96046〜0.96119、木どうしだけが似ている |
| 05 | [Hyperparameter Tuning](notebooks/05_hyperparameter_tuning.ipynb) | Optunaで木の3モデルを調整する | 3モデルとも単体のOOFが上がった(LightGBM +0.000388) |
| 06 | [Ensemble](notebooks/06_ensemble.ipynb) | 5モデルのスタッキング、1モデルずつ抜いた比較、調整で上がった分が混ぜても残るか | OOF 0.961685。調整で上がった単体のOOFは、混ぜると大きく縮む(LightGBMは約1/9) |
| 07 | [Public OOF Stacking](notebooks/07_public_oof_stacking.ipynb) | 公開OOFの点検、メンバー選び・混ぜ方の調整、最終提出の選び方 | 226本。OOF 0.962266 |

## スコア推移

| 段階 | 施策 | OOF AUC | Private LB(上位%) |
|---|---|---:|---:|
| ベースライン | 元の特徴量20個のLightGBM | 0.95846 | 0.95910(76%) |
| 特徴量エンジニアリング | 16個を追加(36個)、3seedの採否基準 | 0.96046 | 0.96102(47%) |
| RealMLPの導入 | LightGBMと混ぜる | +0.000888(LightGBM単体から) | 0.96192(31%) |
| LightGBMのハイパーパラメータ調整 | Optuna 50試行 | +0.000046(RealMLPと混ぜたときの伸び) | 0.96189(32%) |
| 5モデルのスタック | XGBoost・CatBoost・TabPFNを追加 | 0.961685 | 0.96208(29%) |
| 公開OOFの導入 | 点検に合格した222本を追加、混ぜ方の調整 | 0.962266 | **0.96239(1.4%、52位)** |

## プロジェクト構成

```
kaggle-s6e10-airline-satisfaction/
├── notebooks/  # 00〜07の8本(上の表)。1ノートブック1工程
├── src/
│   ├── features.py  # データ読み込み・採用した特徴量の定義
│   ├── modeling.py  # 交差検証・採用したハイパーパラメータ・Optuna・スタッキング
│   ├── public_oof.py  # 公開OOFの点検・形の統一・系統分け
│   ├── kaggle_gpu/  # KaggleのGPUで動かすCatBoostの学習・調整
│   └── *.csv  # 公開OOFの取得先・最終メンバーの一覧
├── data/  # コンペのデータ・予測(リポジトリには含めない)
├── pyproject.toml・uv.lock・.python-version
└── README.md
```

## 使用技術

Python 3.13(uv)、LightGBM・XGBoost・CatBoost、RealMLP(pytabkit)・TabPFN、Optuna、pandas・NumPy・scikit-learn・matplotlib・seaborn。GPUを使うモデルはKaggleで学習した。開発にはClaude Codeを使い、どの実験をするか・どの結果を採用するかは自分で判断した。

## 実行方法

1. クローンして環境を作る

```bash
git clone https://github.com/aramaki5443-art/kaggle-s6e10-airline-satisfaction.git
cd kaggle-s6e10-airline-satisfaction
uv sync
```

2. Kaggleでルールに同意し、APIトークンを設定してから、データを `data/` に置く

```bash
uv run kaggle competitions download -c playground-series-s6e10 -p data
uv run python -m zipfile -e data/playground-series-s6e10.zip data/
```

3. ノートブックを番号順に実行する(CPUで00は約70分、ほかは各数分〜30分)。

4. KaggleのGPUで作るモデル(CatBoost・RealMLP・TabPFN)の予測を `data/` に置く。CatBoostは `src/kaggle_gpu/train_catboost.py --run allcat_t21_cv42`(調整後)・`--run allcat_cv42`(調整前)で作る。RealMLP・TabPFNは公開ノートブックをもとに学習する(04_modelingの4.・5.)。

5. 公開OOFは、`src/public_oof_sources.csv`・`src/late_public_oof_extraction.csv` から、それぞれ `data/pub_oof/raw/`・`data/pub_oof/raw_late/` に取得し、07を `RUN_COLLECTION = True` で実行する(約3.5GB)。

CPUで計算する部分は、03〜07を再実行してコンペ期間中と同じOOF AUCになることを確かめた(2026-12-23)。ただし `expected_legroom` は計算のスレッド数の違いで、作り直すと03のLightGBMが0.960408(コンペ期間中は0.960458)になる。GPUのモデルは小数第5〜6位でずれることがある。

## 外部情報の扱い

公開ノートブック・Discussionのアイデアは、自分のコードで実装し、自分のCVで確かめてから採否を決めた(出典は各ノートブックの該当する節)。公開ノートブックをもとにしたRealMLP・TabPFNのコードと、公開OOFのファイルは、他の参加者の成果物なので含めない。
