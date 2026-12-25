# Kaggle Playground S6E10 — 航空会社の乗客満足度予測

乗客アンケートから「満足」と答えたかを当てるコンペで、**Private LB 0.96239(52位 / 3,748チーム、上位1.4%)** になった分析の記録。**不採用にした施策とその判断の根拠**も、各ノートブックに残している。

## コンペ概要

| 項目 | 内容 |
|---|---|
| コンペ | [Kaggle Playground Series S6E10「Predicting Airline Satisfaction」](https://www.kaggle.com/competitions/playground-series-s6e10)(2026年10月) |
| 課題 | 乗客の属性・遅延時間・サービス評価13項目から、満足したかを当てる二値分類 |
| データ | 人工データ。train 699,635行・test 299,844行。満足の割合は約44% |
| 評価指標 | AUC |

## アプローチ

工程ごとにノートブックにまとめた。詳しい内容は各ノートブックを参照。

| No. | ノートブック | 概要 | 主な成果 |
|---|---|---|---|
| 00 | [Baseline](notebooks/00_baseline.ipynb) | 元の特徴量21個を単変量AUCの高い順に足し、ベースラインを決める | Genderを除く20個を採用 |
| 01 | [EDA](notebooks/01_EDA.ipynb) | 3つの仮説を立てEDAで確かめ、特徴量エンジニアリングの着想を得る | EDAから作った快適さの特徴量が、03のSHAPで1位 |
| 02 | [Preprocessing](notebooks/02_preprocessing.ipynb) | 欠損値の扱い、カテゴリ変数の型を決定 | 欠損(0.04%)は補完しない。カテゴリはstr型からcategory型に変換 |
| 03 | [Feature Engineering](notebooks/03_feature_engineering.ipynb) | 特徴量の採否基準を設定、特徴量エンジニアリング、SHAPの確認 | 16個の特徴量を採用、ベースラインのOOFから+0.00200 |
| 04 | [Modeling](notebooks/04_modeling.ipynb) | XGBoost・CatBoost・RealMLP・TabPFNを作り、LightGBMと精度・予測の相関を比べる | 各モデルのOOFは0.96046〜0.96119だった。木モデルどうしの予測の相関は高く(0.979〜0.983)、モデルの種類が違うと相関が下がる(0.959〜0.971) |
| 05 | [Hyperparameter Tuning](notebooks/05_hyperparameter_tuning.ipynb) | Optunaで木の3モデルを調整する | 3モデルとも単体のOOFが上がった(LightGBM +0.000388・XGBoost +0.000244・CatBoost +0.000076) |
| 06 | [Ensemble](notebooks/06_ensemble.ipynb) | アンサンブル方法を決定 | ロジスティック回帰で各モデルの重みを学ぶスタッキングを採用。ベースラインのOOFから+0.00323 |
| 07 | [Public OOF Stacking](notebooks/07_public_oof_stacking.ipynb) | 公開OOFの点検、スタッキング方法の検討、最終提出の選び方 | 226本のスタッキングで、ベースラインのOOFから+0.00381。手元のOOFで最終提出を選び、Public LB 513位→Private LB 52位 |

実際に取り組んだ順番:

1. ベースライン(カテゴリ変数の型もここで決めた)
2. EDA
3. 特徴量エンジニアリング(欠損値の扱いもこの途中で比べた)
4. RealMLPの追加
5. LightGBMのハイパーパラメータ調整
6. XGBoost・CatBoost・TabPFNの追加と5モデルのスタッキング
7. 公開OOFの導入
8. 最終提出の選択

### 工夫した点

- **特徴量の採否基準を設けた**<br>fold分割の乱数(seed)を変えるだけで、特徴量の効果が約0.00005揺れた。そこで、3つのseedで効果を測り、平均が揺れの大きさ(+0.00003)以上かつ2seed以上で改善した特徴量を採用した([03](notebooks/03_feature_engineering.ipynb))。
- **モデル単体の強化より、アンサンブルを重視した**<br>LightGBMのハイパーパラメータ調整で単体は+0.00041伸びたが(fold分割のseed42)、RealMLPとスタッキングすると+0.000046と、伸びが約1/9に縮んだ。そこで、仕組みの違うモデル(RealMLP・TabPFN)や公開OOFを加え、混ぜるモデルの数と種類を増やすことに時間を使った([05](notebooks/05_hyperparameter_tuning.ipynb)・[06](notebooks/06_ensemble.ipynb)・[07](notebooks/07_public_oof_stacking.ipynb))。
- **公開OOFを点検してから導入した**<br>不適切な公開OOFをスタッキングに入れると、手元のOOFだけが良く見え、Private LBで下がるおそれがある。そこで、2つの点で点検した。行数・欠損がそろっていないものは、trainの行と対応させられないので使えない。答えを見て作ったOOF(ほかのモデルを混ぜた結果など)は、単体のAUCが実際より高く出るので、自分の5モデルのスタック(0.9617)より高いものを除外した(124本中1本)。加えるとOOF(+0.00038)とPublic LB(+0.00043)が同じくらい伸び、甘いOOFによる上乗せは見られなかった([07](notebooks/07_public_oof_stacking.ipynb))。
- **最終提出を手元のOOFで選んだ**<br>評価に使える行数は、Public LBが約6万行、手元のOOFが約70万行(trainの全行)。行数の多い手元のOOFを基準に最終提出を選んだ。その結果、Public LBの順位は513位だったが、Private LBでは52位になった。

## スコア推移

| 段階 | 施策 | OOF AUC | Private LB(上位%) |
|---|---|---:|---:|
| ベースライン | Genderを除く元の特徴量20個で、LightGBMを作成 | 0.95846 | 0.95910(76%) |
| 特徴量エンジニアリング | 新たな特徴量11個を追加(最終的には16個) | 0.96042 | 0.96102(47%) |
| RealMLPの追加 | LightGBMとアンサンブル | 0.96144 | 0.96192(31%) |
| LightGBMのハイパーパラメータ調整 | Optuna 50試行 | 0.96148 | 0.96189(32%) |
| 5モデルのスタック | XGBoost・CatBoost・TabPFNを追加 | 0.96169 | 0.96208(29%) |
| 公開OOFの導入 | 公開OOFを222本追加、スタッキング方法の検討 | 0.96227 | **0.96239(1.4%、52位)** |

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

3. KaggleのGPUで作るモデル(CatBoost・RealMLP・TabPFN)の予測を `data/` に置く。CatBoostは `src/kaggle_gpu/train_catboost.py --run allcat_t21_cv42`(調整後)・`--run allcat_cv42`(調整前)で作る。RealMLP・TabPFNは公開ノートブックをもとに学習する(04_modelingの4.・5.)。

4. 公開OOFは、`src/public_oof_sources.csv`・`src/late_public_oof_extraction.csv` から、それぞれ `data/pub_oof/raw/`・`data/pub_oof/raw_late/` に取得する(約3.5GB)。07は `RUN_COLLECTION = True` にして実行する。

5. ノートブックを番号順に実行する(CPUで00は約70分、ほかは各数分〜30分)。

CPUで計算する部分は、03〜07を再実行してコンペ期間中と同じOOF AUCになることを確かめた(2026-12-23)。ただし `expected_legroom` は計算のスレッド数の違いで、作り直すと03のLightGBMが0.960408(コンペ期間中は0.960458)になる。GPUのモデルは小数第5〜6位でずれることがある。

## 外部情報の扱い

公開ノートブック・Discussionのアイデアは、自分のコードで実装し、自分のCVで確かめてから採否を決めた(出典は各ノートブックの該当する節)。公開ノートブックをもとにしたRealMLP・TabPFNのコードと、公開OOFのファイルは、他の参加者の成果物なので含めない。
