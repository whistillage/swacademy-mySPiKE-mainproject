# NOTICE

이 저장소의 학습 코드(Step 5)는 SPiKE 저자의 공식 구현에서 가져왔다.

- 원본: SPiKE-pytorch, 논문 "Enriching Semantic Profiles into Knowledge Graph for Recommender Systems Using Large Language Models" (Ahn, Shin, Seo, KDD 2026)의 공식 구현 중 `spike/` 폴더. 저자 README에 따르면 SSLRec(https://github.com/HKUDS/SSLRec)을 바탕으로 만들었다.
- 라이선스: Apache License 2.0. 원문은 [`LICENSE-SPiKE.txt`](LICENSE-SPiKE.txt) (저자 저장소의 `LICENSE` 그대로).
- 가져온 날: 2026-11-30. 받아 둔 저자 저장소 사본에서 가져왔다.
- 설계: 「SPiKE 학습 설계서」 (`docs/5_training/SPiKE_학습_설계서.pdf`)

## 저자 코드에서 온 파일

저자 코드는 여러 모델을 돌리는 프레임워크(SSLRec)의 구조라, SPiKE가 쓰는 부분만 이 저장소의 실행 파일 형식(실행 파일 하나 + 모듈 하나)에 맞춰 합쳤다. 각 파일 맨 위 주석에도 출처와 바꾼 내용을 적었다.

| 이 저장소 | 저자 `spike/`의 원본 |
|---|---|
| `spike_model.py` | `models/kg/spike.py`, `models/base_model.py` |
| `train.py` | `main.py`, `config/configurator.py`, `data_utils/data_handler_kg.py`, `data_utils/datasets_kg.py`, `trainer/trainer.py` (`Trainer`), `trainer/metrics.py`, `trainer/logger.py`. 이름으로 찾아 불러오는 `data_utils/build_data_handler.py`, `models/bulid_model.py`, `trainer/build_trainer.py`는 직접 호출로 바꿈 |
| `configs/train/spike.json` | `config/modelconf/spike.yml`의 값 |

원본 파일의 SHA-256:

| 원본 | SHA-256 |
|---|---|
| `main.py` | `26657e43436f9882697b3e34714d718800cddbedb16c33e8b160af0012c084f5` |
| `config/configurator.py` | `cdf38d170f943c97b78ba8e39a7c63e711de61337b1562bb423663e597969bda` |
| `config/modelconf/spike.yml` | `769731c776e7da9a4a257806548ca2eac2ee2564cf58c259e85f1d39da55d5b4` |
| `data_utils/build_data_handler.py` | `d1d7382fa08b9b8f4a5349b898c0376e875dd36fed8bf27a4fe82db7869b478c` |
| `data_utils/data_handler_kg.py` | `05564306ddec2ce856c714c04d7d2f51a5e316ef61bf645486000c5518edff8c` |
| `data_utils/datasets_kg.py` | `815bdb80ea413376f75925144a406e046fcbe17e9470358b184c131211c166d1` |
| `models/bulid_model.py` | `a4d62ecea2d7b50b25ff2db315609526e4e9cccbe91457dd2b23c310982b9b77` |
| `models/base_model.py` | `abf60ee339feb6efb0748003ce87f2d4154a85b0315789dfb958f090c702112a` |
| `models/kg/spike.py` | `9b97a3f3e0de40c44035f78d54498bb333b1206f4ae8bd655e09d02b77311826` |
| `trainer/build_trainer.py` | `4b055d623bd247a034b7541388f98930cb3eb57cf79023e2c5d33a4972f6b7ef` |
| `trainer/trainer.py` | `bb9aa4a9658e20f44fa38b1ed747c4318a59fa0bebc2730fd7aedecd1475f4f5` |
| `trainer/metrics.py` | `c70f5ef0b1fbb7de8db61e27ed593c896a1f1ae79cc613440258a754b4e397ad` |
| `trainer/logger.py` | `eae6d7909b0822cd1a0d9b1dd35f3c63e7305b599f871fdfca41841219493a3c` |

가져오지 않은 것: `trainer/tuner.py`(그리드 탐색), `trainer/trainer.py`의 다른 트레이너 4개, `trainer/utils.py`, 주석만 있는 `__init__.py`들, `models/model_utils.py`·`models/aug_utils.py`·`models/loss_utils.py`(SPiKE가 쓰지 않음), `run_llm.py`(프로필 생성, `make_profiles.py`가 대신함).

## 바꾼 내용

**계산은 바꾸지 않았다.** 데이터 읽기, 음성 샘플 뽑기, 학습, 평가는 저자 코드의 처리 순서를 그대로 두어 난수가 같은 순서로 뽑힌다.

| 파일 | 바꾼 내용 |
|---|---|
| `spike_model.py` | 전역 `configs` 대신 모델을 만들 때 설정 dict를 받음 (`TextAttnHGCN`은 `text_rho`를 인자로). `BaseModel` 대신 `nn.Module`을 바로 상속 (`BaseModel`은 아무도 읽지 않는 속성만 가졌음). 호출되지 않는 메서드와 속성을 뺌: `non_attn_agg`, `forward_ui`, `forward_kg`, `ui_agg`, `kg_agg`, `full_predict`, `create_mae_loss`, `print_shapes`, `generate_kg_drop`, `generate_global_attn_score`, `generate_text_edges`, `_get_indices`, 속성 `node_dropout`·`mae_coef`·`ui_mat`. 인덱스 텐서를 넘파이 배열 하나로 만듦 (값은 같음, torch가 느리다고 경고하던 부분) |
| `train.py` | 저자 프레임워크의 이름으로 불러오기와 전역 설정 대신 직접 호출과 설정 dict. 명령행은 `data/<도메인> --profile --embedding --config --device`. 설정은 YAML 대신 평평한 JSON (아래 표). 데이터 읽기는 저자 `DataHandlerKG`의 처리를 함수로 나눔 (쓰지 않는 `text_item_emb`, `kg_dict`, KG 삼중항 데이터셋은 뺌). 이 저장소의 폴더(prep·프로필·임베딩)를 읽고 개수는 prep `meta.json`에서 가져오며, 학습 전에 세 기록의 해시가 이어지는지 확인함. best epoch는 test 대신 valid로 고르고, test 평가에서는 train과 valid 아이템을 순위에서 뺌 (저자 데이터에는 valid가 없음). 학습은 `Trainer.train`의 조기 종료 경로 그대로이고, 끝난 뒤 모델을 새로 만들지 않고 best 상태를 불러옴 (결과는 같음). 진행 막대(tqdm)를 뺌. 텐서보드에 쓰는 epoch 평균 손실의 나눗수(train 쌍 수 // 묶음 크기)를 최소 1로 함: train 쌍이 묶음보다 적으면 0으로 나누어 멈췄음 (supply, Step 7-5). 다른 곳은 이 값을 쓰지 않음. 출력은 실행 폴더 `data/<도메인>/train/<날짜-시각>_<설정 이름>/` 아래 `train.log`, `best.pth`, `tensorboard/`와 실행 기록 `meta.json`(입력 해시, 설정, 환경, 결과). 평가는 `metrics.py`의 한 번에 계산하는 경로와 recall·ndcg 그대로 (precision, mrr은 뺌). 시드는 numpy·torch·Python `random`을 모두 맞춤 (저자 코드는 `from numpy import random` 때문에 `random.seed`가 numpy를 시드했고, 학습은 Python `random`을 쓰지 않음). Python 3.10 이상에서 돈다 |
| `configs/train/spike.json` | 저자 `spike.yml`의 값을 평평한 키로 옮김 (아래 표) |

**설정 키 대응**

| 이 저장소 | 저자 `spike.yml` |
|---|---|
| `seed`, `epochs`, `batch_size`, `eval_step`, `patience` | `train.seed`, `train.epoch`, `train.batch_size`, `train.test_step`, `train.patience` |
| `lr`, `weight_decay` | `optimizer.lr`, `optimizer.weight_decay` |
| `topk`, `eval_batch_size` | `test.k`, `test.batch_size` |
| `layer_num`, `embedding_size`, `decay_weight`, `node_dropout_rate`, `mess_dropout`, `mess_dropout_rate`, `text_rho`, `align_coef`, `anchor_ratio`, `num_repeat`, `mae_msize` | `model.`의 같은 이름 |

옮기지 않은 키: 코드가 읽지 않는 `model.node_dropout`(노드 드롭아웃은 항상 적용됨)과 `model.mae_coef`, 동작을 고정한 `optimizer.name`(Adam)·`train.loss`(pairwise)·`train.early_stop`·`train.save_model`·`train.tensorboard`·`train.reproducible`·`train.trainer`·`test.metrics`(recall, ndcg)·`test.eval_at_one_forward`, 명령행으로 받는 `data` 묶음, 그리드 탐색 `tune` 묶음.

## 확인

합친 코드를 저자 book 데이터로 돌려 2026-11-18 저자 코드 실행과 비교했다 (2026-11-30).

| | 11-18 저자 코드 (두 번) | 합친 코드 |
|---|---|---|
| 개수 (사용자 / 아이템 / 엔티티 / 관계) | 14,946 / 8,696 / 32,563 / 41 | 같음 |
| epoch 0 손실 (rec / align) | 0.5060 / 0.2207 | 0.5060 / 0.2207 |
| epoch 1 손실 | 0.4337 / 0.1726 | 0.4337 / 0.1726 |
| epoch 0 Recall@20 | 0.0629, 0.0631 | 0.0628 |

평가값의 0.0003 이내 차이는 GPU 연산이 실행마다 조금씩 다른 데서 오며, 11-18의 두 실행 사이에도 있었다.

이 확인에는 저자 데이터 형식을 저자 방식(test로 best epoch 고르기)대로 읽는 확인용 명령행(`--author-data`)을 썼다. 우리 데이터의 book 학습(Step 5-4)이 끝난 뒤 이 명령행과 저자 형식 읽기를 지웠다 (Step 5-5). 남은 코드의 계산은 확인한 때와 같다.
