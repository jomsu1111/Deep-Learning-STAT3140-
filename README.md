# 출시 초기 리뷰로 제품 평점 예측 (딥러닝 STAT 3140 기말 프로젝트)

LSTM + Self-Attention 회귀 모델로 Amazon 상품의 전체 평균 평점을 예측합니다. 입력은 상품의 첫 리뷰 후 6개월 이내에 달린 리뷰 텍스트뿐입니다. 검증 MAE는 0.3893이 나왔습니다.

## 배경 / 문제
신상품은 리뷰가 적어 평가를 믿기 어렵습니다. 초기 리뷰 텍스트만으로 장기 평균 평점을 어느 정도 맞힐 수 있는지, 목표인 MAE 0.5 이내가 가능한지 확인했습니다. 사용자 정보와 상품 메타데이터는 쓰지 않았습니다.

## 방법
- 데이터: Amazon Reviews 2023 (McAuley Lab, Kaggle 사본). 리뷰가 10건 이상인 상품만 골랐습니다. 상품별로 첫 리뷰 후 6개월 이내에 달린 리뷰를 모두 이어 붙여 입력으로 쓰고 그 상품의 전체 평균 평점을 타깃으로 삼았습니다.
- 텍스트 처리: Keras Tokenizer로 상위 10,000단어만 사용하고(`oov_token` 지정), 길이 500으로 뒤쪽을 자르거나 0으로 채웠습니다. 노트북에는 불용어·URL을 제거하는 코드가 없어서 정제는 Tokenizer 기본 설정(소문자 변환, 구두점 제거)이 전부입니다.
- 모델: Embedding(64) → LSTM(64) → Dropout(0.2) → LSTM(32) → Self-Attention → 시간축 평균 → Dense(1). 단방향 2층 LSTM이고 파라미터는 685,473개입니다. 10 epoch, batch 64, Adam, MSE로 학습했습니다.
- 분할: `train_test_split(test_size=0.2, random_state=42)`로 상품 단위로 80:20 무작위 분할했습니다. 시간 순서로 나눈 검증이 아닙니다.

## 결과 (검증셋)
| 지표 | 값 | 출처 |
|---|---|---|
| MAE | 0.3893 | 노트북 셀 21 |
| MAPE | 11.19% | 노트북 셀 23 |

- 데이터 규모: 전체 리뷰 701,528건에서 10건 이상 상품만 추리면 455,218건(상품 13,617개)이 남습니다. 이 중 초기 6개월 리뷰는 157,092건입니다.
- MAE 0.3893은 10 epoch를 모두 돈 마지막 값입니다. 검증 MAE는 7 epoch에서 0.3756까지 내려갔다가 다시 올랐습니다. early stopping은 쓰지 않았습니다.
- 한계: 분할이 무작위라 시간 순서대로 검증하지는 못했습니다. 평점이 높은 쪽에 몰려 있는데도 평점 불균형은 보정하지 않았습니다.

## 내 역할
데이터 전처리, 모델 설계·학습, 보고서 작성을 맡았습니다.

## 실행 방법
데이터는 레포에 없습니다. Kaggle의 Amazon Reviews 2023을 받아 `asin`, `text`, `rating`, `timestamp` 컬럼이 들어 있는 `amazon-reviews-2023.parquet`로 준비합니다.

노트북은 Google Colab(GPU) 기준입니다.
1. Colab에서 `Deep learning final project.ipynb`를 열고 import 셀을 실행한 뒤 `files.upload()`가 있는 셀에서 parquet 파일을 업로드합니다.
2. 같은 셀의 `load_model("my_checkpoint.keras")` 줄은 이전에 저장한 체크포인트를 불러옵니다. 체크포인트는 레포에 없으니 처음 실행할 때는 이 줄을 지우거나 건너뜁니다. 모델 학습 후 같은 이름으로 저장하는 셀은 따로 있습니다.
3. 그림 셀은 한글 폰트 객체 `font_prop`을 쓰는데 노트북 안에 정의가 없습니다. 그림 셀을 돌리기 전에 한글 폰트로 `font_prop`을 직접 정의해야 합니다.

로컬에서 돌리려면 `google.colab` import와 `files.upload()`를 빼고 parquet 경로를 직접 지정합니다.
```bash
pip install pandas numpy scikit-learn tensorflow matplotlib pyarrow
```

## 구조
```
Deep learning final project.ipynb   # 전처리, 모델, 평가 전체
Deep learning final prjocet.pdf     # 제출 보고서
```

## 보고서와 코드가 다른 부분
제출 보고서(PDF)에는 코드와 맞지 않는 설명이 일부 있습니다. 이 README는 코드와 노트북 출력 기준으로 썼습니다.
- 코드는 무작위로 분할하는데 보고서에는 시계열 순서로 정렬해 80:20으로 나눴다고 적혀 있습니다.
- 보고서 결론은 양방향 LSTM이라고 쓰지만 코드는 단방향 2층 LSTM입니다.
- 보고서는 불용어·URL·특수문자를 제거했다고 설명합니다. 노트북에는 Tokenizer 기본 정제 외에 따로 제거하는 코드가 없습니다.

## 참고
- [Amazon Reviews Data 2023 (Kaggle)](https://www.kaggle.com/datasets/wajahat1064/amazon-reviews-data-2023)
- [Attention Mechanism (Wikidocs)](https://wikidocs.net/22893)
- [Keras Tokenizer (Wikidocs)](https://wikidocs.net/182469)
