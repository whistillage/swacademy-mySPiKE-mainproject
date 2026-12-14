# mySPiKE

SPiKE 기반 다중 도메인 추천 시스템 (알고리즘 파트).
원본 SPiKE 코드는 참고용으로만 쓰고, 이 저장소에서 도메인 일반화 파이프라인을 구현한다.

## 구조

```
mySPiKE/
├── validate_dataset.py     input validation for data team submissions   (Step 2)
├── preprocess.py           raw/ -> prep/<version>/                       (Step 2)
├── make_profiles.py        prep/<version>/ -> profile/<version>_<method>/ (Step 3): the command line; every name of
│                           profiles/ is also here (make_profiles.<name>) for the scripts and the tests
├── profiles/               make_profiles.py's code: settings, prompts, prep, raw, llm_server, generate, tracking,
│                           llm_stages, run (one module per part of the LLM profile design)
├── make_embeddings.py      profile/<ver>/llm/ -> profile/<ver>/emb/<encoder>/ (Step 4)
├── train.py                prep + profile/<ver>/emb/<encoder>/ -> train/<run>/ (Step 5; from the authors' code, NOTICE.md)
├── spike_model.py          the SPiKE model (from the authors' code, NOTICE.md)
├── run_pipeline.py         one command: raw/ -> prep -> profiles -> embeddings -> training (Step 6)
├── try_prompts.py          try prompts/<domain>.json on a few entities -> prompt_trial/<time>/ (Step 6)
├── configs/profile/        one JSON file per profile method, e.g. qwen3-4b.json, claude-haiku-5-5.json
├── configs/embedding/      one JSON file per text encoder, e.g. simcse-roberta-large.json
├── configs/train/          one JSON file per training setting, e.g. spike.json (the authors' values)
├── prompts/                domain files: LLM prompts per domain, e.g. book.json (_sample.json: template)
├── tools/                  one-off helpers (e.g. author book data -> spec format)
├── tests/                  pytest
├── docs/                   design documents (PDF), one folder per step: 1_data/ ... 7_experiment/
└── data/                   project data, not tracked by git
    └── <domain>/
        ├── raw/            data team submission (the 5 spec files only)
        ├── DATA_CARD.md    notes from the data team, if any (outside raw/)
        ├── holdout_manifest.json, holdout_item_ids.txt   a copy with items taken out (tools/holdout_items.py)
        ├── photo/<ver>/    product photo texts from the data team, if any (tools/fit_photo_projector.py)
        ├── prep/<ver>/     preprocessing output
        ├── profile/<ver>_<method>/   profiles (Step 3) + embeddings (Step 4)
        │   ├── raw/        item_raw_profiles.jsonl ...
        │   ├── llm/        item_llm_log.jsonl, item_llm_profiles.jsonl ...
        │   ├── emb/<encoder>/  {item,aux,user}_embeddings.npz, meta.json, embed.log (Step 4)
        │   ├── meta.json   prep hash, per-stage config / inputs / stats
        │   └── profile.log
        ├── prompt_trial/<YYYYMMDD-HHMMSS>/   prompt trials: trial.md, trial.jsonl, meta.json (Step 6)
        └── train/<YYYYMMDD-HHMMSS>_<config>/   one folder per training run (Step 5)
            ├── meta.json, train.log, best.pth, tensorboard/
            ├── export/     final user / item / aux vectors + the serving bundle files (tools/export_embeddings.py)
            ├── explain/    the parts of the final vectors, for score reasons (tools/export_explain.py)
            ├── export_text/  projected item text vectors, projection, profile prompt (tools/export_text_vectors.py)
            ├── export_text_user/  the same for users (tools/export_text_vectors.py --entity user)
            ├── export_text_aux/  the same for aux nodes (tools/export_text_vectors.py --entity aux)
            └── export_photo/  projected photo texts of eval items, the projector (tools/fit_photo_projector.py)
```

## 환경

Python 3.10 이상. 패키지 파일은 두 개다: `requirements.txt`(가벼운 것)와 `requirements-gpu.txt`(torch가 필요한 것). 파일 안에도 패키지마다 쓰는 스크립트를 적었다.

| 실행하는 것 | 필요한 패키지 |
|---|---|
| `validate_dataset.py`, `preprocess.py`, `make_profiles.py`의 원시 프로필 단계(`item_raw`, `aux_raw`, `user_raw`), `tools/convert_book.py`, `tools/make_noisy_book.py`, `tools/holdout_items.py` | 없음 (표준 라이브러리만) |
| `make_profiles.py`의 LLM 단계(`item_llm`, `aux_llm`, `user_llm`) | `openai` (`requirements.txt`) + llama.cpp 서버 (아래 「LLM 서버」), 또는 Claude 설정이면 `anthropic` + API 키 (아래 「Claude API」) |
| `make_embeddings.py`, `tools/check_author_embeddings.py` | `torch`, `transformers`, `numpy` (`requirements-gpu.txt`) |
| `train.py`, `tools/export_embeddings.py`, `tools/export_explain.py`, `tools/explain_measure.py` (`--cases 0`) | `torch`, `torch_geometric`, `torch_scatter`, `scipy`, `numpy`, `tensorboard` (`requirements-gpu.txt`) |
| `tools/export_text_vectors.py`, `tools/fit_photo_projector.py`, `tools/explain_measure.py` (문장 빼기) | 위 줄 + `transformers` (`requirements-gpu.txt`) |
| `tools/project_text.py` (저장소 없이 혼자 돈다) | `torch`, `transformers`, `numpy` |
| `run_pipeline.py` | 위 모두 (`requirements.txt` + `requirements-gpu.txt`). 시작 전에 8개 패키지를 한 번에 확인한다 |
| `try_prompts.py` | `openai` + llama.cpp 서버, 또는 `anthropic` + API 키 |
| `tools/vm_rolling_data.py`, `tools/vm_future_check.py` (Step 7 vehicle_market) | 없음 (표준 라이브러리만) |
| `tools/vm_cold_profiles.py` | `anthropic` + API 키 (프로필), `torch`, `transformers`, `numpy` (인코더) |
| `tools/vm_scores.py` | `train.py`와 같음 |
| `tools/vm_rolling_run.py` | 위 모두 + 아래 채점 가상 환경 |
| `tools/vm_score_eval.py` | 구축팀 코드용 가상 환경 `~/venvs/vm_eval`: `pandas`, `numpy`, `pyyaml`, `python-dotenv`, `pycountry`, `requests`. 학습 환경에는 넣지 않는다 |
| 테스트 (`pytest`) | `pytest`, `numpy` (`requirements.txt`). torch가 없으면 인코더·학습 테스트는 건너뛴다. `tests/test_vm_score_eval.py`는 채점 가상 환경과 구축팀 자료가 있을 때만 돈다 |

- `torch`는 GPU에 맞는 빌드를 먼저 설치한다 (사용: 2.7.1+cu128). `torch_scatter`는 그 torch·CUDA 버전용 휠을 PyG 휠 저장소(data.pyg.org/whl)에서 받는다 (사용: 2.1.2+pt27cu128).
- 테스트: 가상환경을 만들고 `pip install -r requirements.txt` 후 `pytest`. LLM 단계 테스트는 가짜 서버를 쓰므로 실제 서버가 없어도 된다.
  ```bash
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python -m pytest
  ```

## LLM 서버 (llama.cpp)

LLM 단계는 llama.cpp의 `llama-server`(OpenAI 호환 API)에 요청한다. 토큰 수도 서버의 API(`/apply-template`, `/tokenize`, `/detokenize`)로 세므로 토크나이저는 따로 받지 않는다 (「LLM 프로필 설계서」 6.1절, 6.4절).

| 항목 | 사용한 것 (book, RTX 5060 8GB) |
|---|---|
| llama.cpp | 릴리스 `b12843`, `llama-b12843-bin-ubuntu-cuda-12.8-x64.tar.gz` + `cudart-llama-b12843-bin-ubuntu-cuda-12.8-x64.tar.gz` ([github.com/ggml-org/llama.cpp/releases](https://github.com/ggml-org/llama.cpp/releases)). cudart 파일(`*.so.12`)을 `llama-server`와 같은 폴더에 둔다 |
| 모델 | Hugging Face `Qwen/Qwen3-4B-GGUF`, 리비전 `bc640142c66e1fdd12af0bd68f40445458f3869b`, 파일 `Qwen3-4B-Q4_K_M.gguf` (2,497,280,256바이트) |
| 모델 SHA-256 | `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` |

```bash
# 서버 실행 (llama-server가 있는 폴더에서)
LD_LIBRARY_PATH=. ./llama-server -m Qwen3-4B-Q4_K_M.gguf --alias Qwen3-4B --jinja -ngl 99 \
    -c 32768 --parallel 4 --host 127.0.0.1 --port 8080
```

- `--alias`: 설정 파일의 `model`과 같은 이름. `make_profiles.py`가 시작할 때 확인한다.
- `--jinja`: 모델의 대화 형식을 쓴다. 사고 모드 끄기(`enable_thinking`)가 이것으로 전달된다.
- **`-c`는 `--parallel` × 설정의 `context_length` 이상.** 슬롯 4개 × 8192 = 32768. 슬롯당 문맥이 `context_length`보다 작으면 시작할 때 멈춘다. `--parallel`은 설정의 `concurrency`와 같게 둔다.
- 서버 주소는 설정의 `base_url`(`http://localhost:8080/v1`). API 키는 설정의 `api_key_env`가 가리키는 환경변수(`LLAMA_API_KEY`)에서 읽고, 없으면 아무 값을 보낸다 (로컬 서버는 확인하지 않음).
- book에서 GPU 메모리 약 7.2GB. LLM 세 단계(호출 46,751건)에 약 9시간 40분이 걸렸다 (아이템 8,475개 2시간 15분, aux 23,330개 3시간 20분, 사용자 14,946명 4시간 7분).
- temperature 0, 같은 seed여도 결과는 실행마다 다르다. 같은 입력의 book 아이템 68개를 다시 만들었더니 글자까지 같은 것은 9개였다 (「개선 사항」 4.12절). 그래서 만든 프로필은 다시 만들지 않고 재사용한다.

## Claude API

LLM 단계는 llama-server 대신 Claude API로도 만들 수 있다 (「LLM 프로필 설계서」 6.7절). 설정 파일에 `"backend": "claude"`가 있으면 그렇게 한다 (`configs/profile/claude-haiku-5-5.json`). 로컬 서버가 GPU를 쓰지 않으므로 `run_pipeline.py`는 서버 확인을 건너뛰고 한 명령으로 학습까지 간다.

```bash
pip install -r requirements.txt              # anthropic 포함
# 키는 저장소 밖 파일에 두고(예: ~/.config/anthropic/env, chmod 600) 실행 전에 읽는다. 파일 내용:
#   export ANTHROPIC_API_KEY=...
#   export ANTHROPIC_WORKSPACE_ID=wrkspc_...   # 워크스페이스에 묶이지 않은 키일 때만
. ~/.config/anthropic/env
python try_prompts.py data/<domain> --prep v1 --config configs/profile/claude-haiku-5-5.json --n 3
python run_pipeline.py data/<domain> --profile-config configs/profile/claude-haiku-5-5.json
```

- 설정 파일에는 환경변수 이름만 있다. 키를 설정 파일이나 저장소에 넣지 않는다. 키가 없으면 시작 전에 멈춘다 (종료 코드 2).
- 출력 폴더는 `profile/<prep 버전>_claude-haiku-5-5/`이다.
- interior 다이닝 v2로 시험 생성한 34개는 모두 성공했다. v3 전체(약 5만 2천 개)의 비용 추정은 약 $13이다. 동시 요청 64개는 계정의 분당 한도 안이다.

## 텍스트 인코더

`make_embeddings.py`는 LLM 프로필 글을 문장 인코더로 1024차원 벡터로 바꾼다 (「임베딩 설계서」).

| 항목 | 사용한 것 (book, RTX 5060 8GB) |
|---|---|
| 모델 | Hugging Face `princeton-nlp/sup-simcse-roberta-large`, 리비전 `96d164d9950b72f4ce179cb1eb3414de0910953f` |
| 가중치 | `pytorch_model.bin` (1,421,571,527바이트), SHA-256 `b97bbd5aa01a5ab66f6e2d8bb96bb78aa01f81238787cfa9dc28b3f950f3da78` |
| 벡터 | 마지막 층 CLS 토큰 벡터 (`pooling` `cls`), fp32, 정규화 없음. 저자 글을 넣으면 저자 벡터가 그대로 나온다 (코사인 1.000000, `tools/check_author_embeddings.py`) |

- 모델은 처음 실행할 때 Hugging Face 캐시(`~/.cache/huggingface/hub`)에 받는다 (설정·토크나이저 파일과 가중치 파일 하나, 약 1.4GB). 그다음부터는 캐시를 쓴다. 가중치는 해시를 확인한 뒤 불러온다.
- GPU 메모리 약 2GB. **llama-server와 동시에 돌리지 않는다** (서버가 약 7.2GB를 씀).
- book 46,751개(아이템 8,475 / aux 23,330 / 사용자 14,946)에 약 25분, 결과 파일은 약 192MB였다.

## 학습 결과 (book)

`train.py`로 book을 저자 설정(`configs/train/spike.json`) 그대로 학습했다 (2026-11-30, 코드 `e1db761`, RTX 5060 8GB). 500 epoch를 모두 돌았고 (조기 종료 없음) 약 4시간 (epoch당 약 29초) 걸렸다. best epoch는 490이다 (저자 재실행도 490).

| | R@10 | R@20 | R@40 | N@10 | N@20 | N@40 |
|---|---|---|---|---|---|---|
| 논문 Table 2 (SPiKE, Books) | 0.1518 | 0.2186 | 0.3023 | 0.1120 | 0.1335 | 0.1568 |
| 저자 코드·데이터 재실행 (2026-11-18) | 0.1527 | 0.2176 | 0.3021 | 0.1122 | 0.1333 | 0.1567 |
| **우리 데이터, test** | **0.1352** | **0.1985** | **0.2818** | **0.0856** | **0.1041** | **0.1244** |
| 우리 데이터, valid (best epoch를 고른 값) | 0.1303 | 0.1926 | 0.2746 | 0.0723 | 0.0889 | 0.1068 |

R@20이 저자 재실행보다 8.8% 낮다. 다만 아래처럼 조건이 달라 같은 실험의 비교는 아니다.

| | 저자 | 우리 |
|---|---|---|
| 아이템 | 8,696 | 8,475 (상호작용 없는 221개를 전처리에서 뺌) |
| 분할 (상호작용 169,273개) | train 70% / test 30% | train 68% / valid 12% / test 20% |
| 사용자당 test 아이템 | 평균 3.4개 (1개뿐인 사용자 22%) | 평균 2.2개 (1개뿐인 사용자 54%) |
| best epoch 고르기 | test로 | valid로 |
| 프로필 LLM | gpt-4o-mini | Qwen3-4B (로컬) |
| 아이템 프로필에 넣은 리뷰 | test 리뷰 포함 | train 리뷰만 |

- 분할 차이로는 recall 차이가 설명되지 않는다. train 인기순 추천의 R@20은 두 분할에서 거의 같다 (저자 test 0.0571, 우리 test 0.0591).
- NDCG는 사용자당 정답이 적으면 낮게 나온다. 인기순 추천도 우리 분할에서 낮다 (N@20 0.0323 → 0.0292). 그래서 NDCG는 두 분할 사이에서 바로 비교하지 않는다.
- 프로필 LLM의 영향과 리뷰 범위의 영향은 이 결과만으로 나눌 수 없다. 자세한 비교와 실행 기록은 「book 학습 결과 보고서」, 대조 실험(Step 7)은 「개선 사항」 5.6절.

## 새 도메인 추가

구축팀이 새 도메인 데이터를 주면 코드를 고치지 않고 아래 순서로 학습까지 돌린다 (「도메인 일반화 설계서」 3장).

**새로 써야 하는 파일은 두 가지뿐이다.**

| 파일 | 누가 | 내용 |
|---|---|---|
| `data/<domain>/raw/` 5개 파일 | 구축팀 | 「데이터 명세서」의 형식. 데이터 카드 같은 설명 파일은 `raw/` 밖 `data/<domain>/`에 둔다 |
| `prompts/<domain>.json` | 도메인 담당자 (알고리즘 파트 검토) | `prompts/_sample.json`을 복사해 LLM 프롬프트 3개(`item`, `aux`, `user`)를 쓴다. 선택으로 `aux_items_word`(aux 원시 프로필 첫 줄 `... associated with the following <단어>:`의 단어, 기본 `works`), `input_language`(`en` 기본 / `ko`, 아래) |

- 도메인 이름(`<domain>`)은 영어 소문자, 숫자, `_`만 쓰고 `_`로 시작하지 않는다.
- 리뷰나 아이템 이름의 10% 이상에 한글이 있으면 한국어 데이터로 보고 파이프라인이 시작 전에 멈춘다. 한국어 데이터는 도메인 파일에 `"input_language": "ko"`를 적고 Claude 프로필 설정(`configs/profile/claude-haiku-5-5.json`)으로 돌린다. 프롬프트에 영어로 답하라고 적어, 프로필(그리고 영어 인코더가 읽는 글)은 영어로 만든다 (「도메인 일반화 설계서」 7.2절).

**순서**

```bash
python preprocess.py data/<domain> --version v1      # 1. 검증과 전처리 (시험 생성에 prep이 필요)
#                                                      2. prompts/<domain>.json 작성
python try_prompts.py data/<domain> --prep v1        # 3. LLM 서버를 켜고 시험 생성 -> prompt_trial/<time>/trial.md를 읽고 고침
python run_pipeline.py data/<domain>                 # 4. 프로필까지 만들고, 서버가 켜져 있어 종료 코드 6으로 멈춤
python run_pipeline.py data/<domain>                 # 5. 서버를 끄고 같은 명령: 임베딩과 학습, 마지막에 결과 요약
```

**바꿀 수 있는 옵션** (기본값으로 돌리는 것이 원칙. 바꿀 때는 기존 설정 파일을 고치지 않고 새 이름의 파일을 만든다)

| 옵션 | 기본값 | 바꾸는 때 | 방법 |
|---|---|---|---|
| aux 머리 문장 단어 | `works` | 아이템이 작품이 아닐 때 (상품, 가게 등) | `prompts/<domain>.json`의 `aux_items_word` |
| 전처리 분할·필터 | 7:1:2, 사용자 최소 5건 | 도메인에 다른 기준이 필요할 때 | `preprocess.py`를 새 버전으로 직접 실행하고 `run_pipeline.py --prep <버전>` |
| 프로필 설정 | `configs/profile/qwen3-4b.json` | 다른 LLM, 상한 실험 | `--profile-config` |
| 인코더 | `configs/embedding/simcse-roberta-large.json` | 한국어 도메인 (아직 지원하지 않음) | `--embedding-config` |
| 학습 설정 | `configs/train/spike.json` (저자 값) | Step 7에서 도메인에 맞게 조정한 값. 예: `spike-small.json`(train 쌍이 수백 개인 아주 작은 데이터: 묶음 32, 가리는 KG 연결 4) | `--train-config` |
| 학습 장치 | `cuda` | GPU가 없을 때 | `--device cpu` |

## 사용법

```bash
# 한 명령 파이프라인: 준비 확인 -> 전처리 -> 프로필 -> LLM 서버 확인 -> 임베딩 -> 학습 -> 요약
python run_pipeline.py data/<domain> [--prep v1] [--profile-config configs/profile/qwen3-4b.json] \
    [--embedding-config configs/embedding/simcse-roberta-large.json] [--train-config configs/train/spike.json] [--device cuda]
#   단계마다 아래 스크립트의 main()을 같은 인자로 부른다. 끝난 단계는 건너뛴다
#     전처리: prep의 기록된 raw 해시가 지금 raw와 같으면 건너뜀 (다르면 종료 코드 3, 새 prep 버전으로)
#     학습: 입력 해시와 설정이 같은 끝난 실행이 있으면 건너뜀
#   LLM 서버가 켜져 있으면 임베딩 전에 멈춘다 (종료 코드 6). 서버를 끄고 같은 명령을 다시 실행한다
#   종료 코드: 0 완료 / 2 준비 확인 실패 (아무것도 만들지 않음) / 3 prep이 다른 raw로 만든 것 / 6 서버가 켜져 있음
#     / 그 밖: 멈춘 단계의 종료 코드 (출력에 단계 이름)

# 프롬프트 시험 생성 (prep, prompts/<domain>.json, 실행 중인 llama-server가 필요)
python try_prompts.py data/<domain> --prep v1 [--config configs/profile/qwen3-4b.json] [--n 10] [--seed 0]
#   아이템·aux·사용자를 n개씩 무작위로 골라 본 실행과 같은 코드로 LLM 프로필을 만든다 (n 10이면 book에서 88번, 약 1분 40초)
#   출력: data/<domain>/prompt_trial/<YYYYMMDD-HHMMSS>/ (trial.md 읽는 파일, trial.jsonl, meta.json). profile/에는 쓰지 않음
#   종료 코드: 0 완료 / 2 설정 오류 / 3 prep 오류 / 5 서버 오류

# 아래는 단계별로 따로 실행하는 방법이다 (run_pipeline.py가 이 명령들을 차례로 부른다)

# 제출 데이터 검증 (에러가 있으면 종료 코드 1)
python validate_dataset.py data/<domain>/raw [--json report.json]

# 전처리 (내부에서 검증을 다시 실행, 에러가 있으면 중단)
python preprocess.py data/<domain> --version v1

# 프로필 생성: 여섯 단계를 한 번에 (끝난 단계는 건너뛰고, 성공하지 못한 첫 단계에서 그 종료 코드로 멈춤)
python make_profiles.py data/<domain> --prep v1 --config configs/profile/qwen3-4b.json --stage all
# 또는 단계별로 (item_raw -> item_llm -> aux_raw -> aux_llm, user_raw -> user_llm)
python make_profiles.py data/<domain> --prep v1 --config configs/profile/qwen3-4b.json --stage item_raw
python make_profiles.py data/<domain> --prep v1 --config configs/profile/qwen3-4b.json --stage item_llm
python make_profiles.py data/<domain> --prep v1 --config configs/profile/qwen3-4b.json --stage aux_raw
python make_profiles.py data/<domain> --prep v1 --config configs/profile/qwen3-4b.json --stage aux_llm
python make_profiles.py data/<domain> --prep v1 --config configs/profile/qwen3-4b.json --stage user_raw
python make_profiles.py data/<domain> --prep v1 --config configs/profile/qwen3-4b.json --stage user_llm
#   출력: data/<domain>/profile/v1_qwen3-4b/  (폴더 이름 = <prep 버전>_<설정 파일 이름>)
#   LLM 단계(item_llm, aux_llm, user_llm)는 prompts/<domain>.json과 실행 중인 llama-server가 필요하다.
#   aux_raw도 prompts/<domain>.json을 읽는다 (aux_items_word). 끝난 LLM 단계는 서버 없이 건너뛴다
#   aux_raw와 user_raw는 item_llm이 끝나야 실행된다 (아이템 LLM 프로필을 넣으므로). aux와 user는 서로 독립
#   같은 폴더에 make_profiles.py를 두 개 동시에 돌리지 않는다 (meta.json 기록이 서로 덮어써질 수 있음)
#   종료 코드: 0 성공 / 2 설정 오류 / 3 prep·추적 오류 / 4 미완료 (일부 실패) / 5 서버 오류
#   완료된 단계는 건너뛴다. 다시 만들려면 출력 파일을 직접 지운다.
#   LLM 단계가 중간에 멈추거나 미완료로 끝나면 같은 명령으로 다시 실행한다 (성공한 것은 건너뜀).
#     내용 실패(content_failed)는 같은 seed로 다시 보내므로 대개 다시 실패한다 (설계서 6.5절).
#   설정이나 프롬프트를 바꾸려면 새 이름의 설정 파일을 만든다 (새 폴더가 생김).

# 텍스트 임베딩 (프로필의 item_llm, aux_llm, user_llm이 끝나야 실행된다)
python make_embeddings.py data/<domain> --profile v1_qwen3-4b --config configs/embedding/simcse-roberta-large.json
#   출력: data/<domain>/profile/v1_qwen3-4b/emb/simcse-roberta-large/  (폴더 이름 = 설정 파일 이름)
#     {item,aux,user}_embeddings.npz: ids (번호 문자열) + embeddings (float32 [개수, 1024]). aux 번호는 KG node_idx
#   종료 코드: 0 성공 / 2 설정 오류 (모델을 받을 수 없음, 가중치 해시 불일치 포함) / 3 추적 오류
#   완료된 임베딩은 건너뛴다. 다시 만들려면 폴더를 직접 지운다. 인코더를 바꾸려면 새 이름의 설정 파일을 만든다.

# 우리 인코더가 저자 글에서 저자 벡터를 그대로 내는지 확인 (풀링 3가지를 비교, 읽기만 함)
python tools/check_author_embeddings.py ../SPiKE/spike/datasets/kg/amazon-book_kg --config configs/embedding/simcse-roberta-large.json

# 학습 (임베딩까지 끝나야 실행된다)
python train.py data/<domain> --profile v1_qwen3-4b --embedding simcse-roberta-large --config configs/train/spike.json
#   prep 버전은 프로필 meta.json에서 가져온다. 학습 전에 임베딩 -> 프로필 -> prep 기록이 이어지는지 확인한다
#   valid로 best epoch를 고르고, test는 마지막에 한 번 평가한다 (train·valid 아이템은 순위에서 뺌)
#   출력: data/<domain>/train/<YYYYMMDD-HHMMSS>_<설정 파일 이름>/ (meta.json, train.log, best.pth, tensorboard/)
#     meta.json: 입력 버전과 해시, 설정, 환경, 상태(incomplete / done), best epoch, valid·test 결과
#   종료 코드: 0 성공 / 2 설정 오류 / 3 추적 오류 (입력 기록이 서로 맞지 않음)

# 서비스용 최종 벡터와 서빙 묶음 내보내기 (끝난 학습 하나에서. 점수 = 사용자 벡터 · 상품 벡터, 정규화 없음)
python tools/export_embeddings.py data/<domain>/train/<YYYYMMDD-HHMMSS>_spike
#   출력: <학습 폴더>/export/
#     user_emb.f32, item_emb.f32: float32 little-endian, 행 우선 [개수, 64], 머리글 없음
#     user_ids.txt, item_ids.txt: n번째 줄 = 벡터 n번째 행의 원래 ID
#     aux_emb.f32, aux_ids.txt: aux 노드의 같은 형식 (KG를 쓴 학습만). 같은 전파의 출력이지만 사용자 점수로 학습하지 않았다:
#       상품·사용자 벡터와 코사인으로 비교한다 (정렬 학습이 길이 1로 만든 벡터의 코사인을 텍스트 코사인에 맞춤)
#     sample_scores.csv: 확인용 사용자 3명 x 상위 상품 5개와 점수 (산 상품 제외)
#     purchases.txt: n번째 줄 = 사용자 n행이 산 상품의 행 번호 (train, valid, test 전부, 오름차순, 공백 구분)
#     items.csv, kg.csv, auxs.csv, relations.csv: 데이터 명세서 형식. 학습에 쓴 prep에서 만들어 모델이 아는 상품만
#     manifest.json: 형식(formatVersion 2), 학습 출처, 확인 결과, 파일 해시
#   내보낸 파일로 test 점수를 다시 계산해 meta.json과 맞고, 다시 읽은 aux 벡터가 모델 출력과 같을 때만 export/가 생긴다
#   종료 코드: 0 성공 / 2 사용 오류 (끝나지 않은 학습, export/가 이미 있음) / 3 추적 오류 (학습 후 입력이 바뀜, 점수 불일치)

# 추천 이유용 부분 값 내보내기 (export/가 있는 학습 하나에서. 「SPiKE 추천 이유 설명 설계서」 4.1절)
python tools/export_explain.py data/<domain>/train/<YYYYMMDD-HHMMSS>_spike
#   최종 벡터를 부분의 일차 결합으로 나눌 값: 점수 = Σ (사용자 쪽 부분 × 상품 쪽 부분)이 정확히 성립한다 (2단계 전파 학습만)
#   출력: <학습 폴더>/explain/ (float32 little-endian, 행 우선, 머리글 없음)
#     entity_own.f32, entity_text.f32, entity_hop1.f32: 상품·aux 노드의 고유 벡터, 설명 글 몫, 1단계 출력 [노드, 64]
#     edges.i32, edge_coef.f32, relation_emb.f32: KG 간선 (head, tail, type), 간선 계수 (주의 가중치 ÷ 길이 맞춤 값) [간선, 2단계, 머리 2], 간선 종류 벡터
#     user_own.f32, user_norm.f32: 사용자 고유 벡터, 단계별 길이 맞춤 값 m1, m2
#     train_items.txt: n번째 줄 = 사용자 n행이 학습에 쓴 상품 행 (purchases.txt와 달리 valid·test 제외)
#     manifest.json: 계산식, 학습 출처, 비교한 export/ 파일 해시, 확인 결과, 파일 해시
#   부분만으로 다시 만든 사용자·상품·aux 벡터가 export/와 같을 때만 (허용 1e-5) explain/가 생긴다
#   종료 코드: 0 성공 / 2 사용 오류 (export/ 없음, explain/가 이미 있음, 2단계가 아닌 학습) / 3 추적 오류 (입력·export/가 바뀜, 다시 만든 벡터 불일치)

# 추천 이유 측정 재현 (설계서 2.3, 2.4절의 표. 손님 200명 x 상위 10개, 시드 고정)
python tools/explain_measure.py data/<domain>/train/<YYYYMMDD-HHMMSS>_spike --out <domain>.json   # --cases 0: 문장 빼기 생략
python tools/explain_measure.py --table wine.json comics.json ...                                  # 여러 도메인의 표 (마크다운)
#   분해 확인 (몫 합 = 점수), 몫의 구성, 집중도, 반사실 시험 (근거 상품 / 무작위 상품을 기록에서 뺄 때의 순위), 문장 빼기

# 서비스용 투영 텍스트 벡터, 투영 코드, 프로필 프롬프트 내보내기 (텍스트를 쓴 학습 하나에서)
python tools/export_text_vectors.py data/<domain>/train/<YYYYMMDD-HHMMSS>_spike --examples <item_id>,<item_id>,...
python tools/export_text_vectors.py data/<domain>/train/<YYYYMMDD-HHMMSS>_spike --entity user --examples <user_id>,...
python tools/export_text_vectors.py data/<domain>/train/<YYYYMMDD-HHMMSS>_spike --entity aux --examples <aux_id>,...
#   상품(사용자) 프로필 글 벡터를 학습된 상품(사용자) 텍스트 투영망(1024 -> 1024, ReLU, -> 64)에 넣은 마지막 층 출력, L2 정규화 (점수 = 코사인)
#   aux는 상품과 같은 투영망(KG 노드 공용)에 aux 프로필 글 벡터를 넣는다 (KG를 쓴 학습만)
#   출력: <학습 폴더>/export_text/ (상품, 기본), export_text_user/ (--entity user), export_text_aux/ (--entity aux).
#   아래 item은 user, aux로 바뀐다
#     item_text_emb.f32: float32 little-endian, 행 우선 [상품 수, 64], 머리글 없음. item_ids.txt: export/와 같은 순서
#     text_proj_item.npz: 투영망 가중치 w1, b1, w2, b2 + 인코더 설정. project_text.py: tools/project_text.py 사본
#     profile_prompt.md: 프로필 프롬프트, 요청 설정, 원재료 글 규칙, --examples의 입력과 결과
#     item_text_encoder.f32: 프로필 글의 인코더 벡터 [상품 수, 1024] (투영 전 입력, 학습이 쓴 그 벡터). 새 글(검색 질문 등)과
#       인코더 공간에서 코사인으로 비교하는 용도 (project_text.py --encoder-only). 투영 벡터, 학습 벡터와는 섞지 않는다
#     manifest.json: 형식, 계산 방법 한 줄, 학습 출처, 확인 결과, 파일 해시
#   다시 읽은 인코더 벡터가 학습의 것과 같고, 가중치 파일로, 그리고 프로필 글부터 인코더까지 다시 계산해 벡터가 맞을 때만 폴더가 생긴다
#   투영 벡터는 같은 학습의 투영 벡터끼리 비교한다: 상품끼리, 또는 사용자·상품·aux 투영끼리 (정렬 학습이 셋을 섞어 맞춤)
#   다른 학습의 투영, export/의 user_emb, item_emb, aux_emb와는 섞어 내적하지 않는다
#   종료 코드: 0 성공 / 2 사용 오류 (끝나지 않은 학습, 텍스트를 쓰지 않은 학습, KG 없는 학습의 aux, 내보낼 폴더가 이미 있음,
#     인코더 없음) / 3 추적 오류

# 새 프로필 글 -> 64차원 투영 텍스트 벡터 (export_text*/ 안의 두 파일만 있으면 된다)
python tools/project_text.py <export_text>/text_proj_item.npz profiles.jsonl out     # 사용자 글은 text_proj_user.npz, aux 글은 text_proj_aux.npz
#   profiles.jsonl: 한 줄에 {"id": ..., "text": ...} 하나. 출력: out.f32 (float32 [개수, 64]), out_ids.txt
#   --encoder-only: 투영하지 않은 인코더 벡터 [개수, 1024]를 쓴다 (<side>_text_encoder.f32와 코사인 비교용)
#   인코더는 가중치 파일에 적힌 Hugging Face 모델·revision을 받아 sha256을 확인한 뒤 쓴다

# 사진 글 투영기: train 사진 글 -> 학습된 상품 벡터(export/item_emb.f32)로 맞추고, eval 사진 글을 투영 (export/가 먼저 있어야 한다)
python tools/fit_photo_projector.py data/<domain>/train/<YYYYMMDD-HHMMSS>_spike --photo data/<domain>/photo/<ver>
#   사진 글 폴더: train_ids.txt, eval_ids.txt, excluded_from_training_ids.txt(없어도 됨), train/photo_run<k>.jsonl, eval/photo_run<k>.jsonl
#     ({"item_id", "text"} 한 줄에 하나, ids 파일 순서). train 상품은 eval, excluded와 겹치면 안 되고 학습 모델에 있어야 한다
#   글 벡터 = 학습 임베딩과 같은 인코더 설정. 투영기 = v = W·x + b, ridge 회귀 (글 하나와 그 상품의 학습 벡터가 한 쌍)
#   alpha는 train 상품을 5묶음으로 나눈 교차 검증으로 고른다 (한 상품의 글은 한 묶음). eval 글은 맞춘 뒤 투영만 한다
#   출력: <학습 폴더>/export_photo/
#     eval_photo_run<k>.f32: float32 little-endian, 행 우선 [eval 상품 수, 64]. eval_ids.txt: n번째 줄 = n번째 행의 item_id
#     eval_photo_avg<n>.f32 + eval_photo_avg<n>_ids.txt (회분이 n ≥ 2개일 때): 회분별 벡터의 행별 평균, ids는 eval_ids.txt와 같음
#     photo_proj.npz: w, b, alpha + 인코더 설정. manifest.json: 교차 검증 표와 점수, 입력 해시, 확인 결과, 파일 해시
#   학습 벡터와 같은 공간 (user_emb와 내적, item_emb와 코사인). ridge가 길이를 줄이므로 실제 상품과 섞어 내적 순위를 내면 불리하다
#   종료 코드: 0 성공 / 2 사용 오류 (export/ 없음, 이미 있음, 사진 글 폴더 오류, 인코더 없음) / 3 추적 오류 (export/ 바뀜, alpha가 격자 끝)

# 저자 book 데이터 -> 명세 형식 5개 파일 (data/book/raw/)
python tools/convert_book.py ../SPiKE/spike/datasets/kg/amazon-book_kg data/book/raw

# 일부러 참고 조건을 어긴 시험용 데이터 (data/book_noisy/raw/ + noisy_manifest.json)
python tools/make_noisy_book.py data/book/raw data/book_noisy

# 상품 몇 개를 통째로 뺀 사본 도메인 (학습이 한 번도 보지 않은 상품으로 시험할 때)
python tools/holdout_items.py data/<domain> ids.txt data/<새 도메인>
#   ids.txt: 한 줄에 상품 ID 하나. items.csv의 그 행, 그 상품이 든 interactions.jsonl 행, 그 상품이 head나 tail인 kg.csv 행을 뺀다
#   빼고 나서 고립된 것(트리플이 없어진 상품, 상품과 연결이 없어진 aux, 쓰이지 않게 된 관계)도 함께 뺀다. 남은 행은 원본 바이트 그대로
#   최소 구매 수 밑으로 내려간 사용자는 다른 도메인처럼 전처리가 뺀다
#   출력: data/<새 도메인>/raw/ + holdout_item_ids.txt + holdout_manifest.json (원본·출력 해시, 뺀 것, 전처리가 더 뺄 사용자 수)
#   새 도메인은 다른 도메인과 같이 prompts/<새 도메인>.json을 두고 run_pipeline.py로 돌린다
#   종료 코드: 0 완료 / 2 사용 오류 (items.csv에 없는 ID, 두 번 나온 ID, raw/가 이미 있음) / 3 다시 읽은 출력이 예상과 다름

# vehicle_market 시간 순서 평가 (Step 7, 「vehicle_market 시간 순서 평가 설계서」). Claude API 키와 채점 가상 환경이 필요하다
python tools/vm_rolling_run.py trial --device cuda          # 학습 설정 시험 (한 번. 결과가 configs/train/vm-rolling.json)
python tools/vm_rolling_run.py run <실험> --train-config configs/train/vm-rolling.json --device cuda
#   실험: main, norev, nokg, nomkt, nofta, textoff, qtr (평가 분기 2025Q4 ~ 2026Q3), ops (2026Q4 운영 추천)
#   평가 분기 P마다: 자료 폴더 준비 (vm_rolling_data.py -> preprocess.py --no-split -> make_profiles.py --domain-file
#     vehicle_market_v2 -> make_embeddings.py -> vm_cold_profiles.py) -> P-1로 검증하는 1차 학습 두 개 (이력 전체 / 최근 8개 분기)
#     -> 검증 Recall@10이 높은 이력과 E 고르기 -> P 전 자료로 E epoch 2차 학습 -> 콜드 스타트 점수 (vm_scores.py cold)
#   끝나면 구축팀 형식 파일로 모으고 (vm_scores.py collect) 채점 가상 환경에서 채점한다 (vm_score_eval.py, --eval-python)
#   출력: data/vehicle_market_v2_<실험>_c<분기>/ (자료 폴더), data/vehicle_market_v2_rolling/<실험>/ (rolling_run.json,
#     recommendations_eval.csv, score/. ops는 recommendations.csv)
#   끝난 단계는 건너뛴다. 멈추면 같은 명령으로 다시 실행한다
```

## 문서 (`docs/`)

문서는 단계별 폴더(`1_data/` … `7_experiment/`)에 둔다. 여러 단계에 걸친 문서는 `docs/` 바로 아래에 둔다.

| 문서 | 내용 |
|---|---|
| 1_data/SPiKE_데이터_명세서 | 구축팀 제출 형식 (raw/ 5개 파일) |
| 1_data/SPiKE_데이터셋_구조_보고서 | 저자 배포 데이터 분석 |
| 2_preprocessing/SPiKE_데이터_전처리_설계서 | Step 2 설계 |
| 2_preprocessing/SPiKE_데이터_전처리_구현_결과_보고서 | 검증·전처리 구현과 확인 결과 |
| 3_profile/SPiKE_LLM_프로필_설계서 | Step 3 원시·LLM 프로필 설계 |
| 4_embedding/SPiKE_임베딩_설계서 | Step 4 프로필 텍스트 임베딩 설계와 book 실행 결과 |
| 5_training/SPiKE_학습_설계서 | Step 5 학습 설계와 book 결과: 저자 코드 가져오기, 우리 데이터 연결, valid로 모델 고르기, 저자 숫자와의 비교 |
| 5_training/SPiKE_book_학습_결과_보고서 | book 학습 실행의 기록 (Step 7 실험의 기준): 입력·설정·환경, 결과와 학습 곡선, 저자 결과와의 비교, 시간·메모리, 실행 간 차이 |
| 6_generalization/SPiKE_도메인_일반화_설계서 | Step 6 설계와 결과: 도메인마다 달라지는 것, 새 도메인 추가 절차, 도메인 파일, 한 명령 파이프라인, 프롬프트 시험 생성 |
| 7_experiment/SPiKE_interior_학습_결과_보고서 | interior 첫 전체 실행의 기록 (Step 7 interior 실험의 기준): 단계별 시간과 결과, 입력·설정·환경, 결과와 학습 곡선, 인기순 추천·book과의 비교 |
| 7_experiment/SPiKE_interior_반복_학습_실험_보고서 | Step 7 첫 실험: interior를 같은 설정으로 반복 학습했을 때 결과의 차이와, 이후 실험의 비교 기준 |
| 7_experiment/SPiKE_interior_텍스트_제거_실험_보고서 | Step 7 두 번째 실험: interior에서 프로필 텍스트를 끄고 학습한 결과 (v2 seed 3개, v3 + Claude 프로필 1회)와, 텍스트가 성능을 올리지 못한 원인 분석, 지식 그래프 변경의 몫 |
| 7_experiment/SPiKE_interior_dining_v3_학습_결과_보고서 | 구축팀 v3 데이터 + Claude API 프로필로 한 전체 실행의 기록 (v3 실험의 기준): v2와 달라진 것, 결과와 판단, 추천 특성, 서비스용 벡터 내보내기 |
| 7_experiment/SPiKE_interior_dining_v4_학습_결과_보고서 | 구축팀 dining v4a(카테고리 정리) · v4b(카테고리 짝 관계) 실행의 기록: v3와 같은 test로 한 비교와 판단, 학습을 멈춘 지점과 점수 차이, 추천의 카테고리 구성, 옮긴 상품의 상품 이웃, Other Dining Accessories, API 한도로 멈췄다 이어서 만든 v4a 프로필의 확인 |
| 7_experiment/SPiKE_interior_room_v1_학습_결과_보고서 | 구축팀의 두 번째 interior 데이터셋(방 꾸미기) 첫 전체 실행의 기록 (room 실험의 기준): dining과 다른 점, 결과와 인기순 비교, 추천 특성, 다음 실험 후보 |
| 7_experiment/SPiKE_interior_room_v4_학습_결과_보고서 | 구축팀 room v4 데이터의 기록: 카테고리 짝 관계(v4b)와 전파 층 3의 효과, 같은 데이터 두 번 학습으로 잰 흔들림과 판단, 추천의 카테고리 구성과 상품 이웃, 구축팀에 보낸 벡터 |
| 7_experiment/SPiKE_interior_room_v4b_mu3_학습_결과_보고서 | 구축팀 room v4b_mu3(사용자 최소 리뷰 3건, 상호작용 3.7배) 실행의 기록: 8 GB GPU에 맞춘 기준점 비율 0.07, 인기순 대비와 train 상품 수별 비교, v4b에도 있던 사용자의 비교, 추천의 카테고리 구성과 상품 이웃, 리뷰 3건 사용자의 프로필과 Haiku 사용량, 구축팀에 보낸 벡터 |
| 7_experiment/SPiKE_supply_v1_학습_결과_보고서 | 첫 한국어 도메인 supply(자동차 공급망 대체 조달) 첫 전체 실행의 기록: 정한 것(한국어 처리, 사용자 기준, 학습 설정 2가지), 전체 순위와 품목 안 순위 평가, 데이터 부족, 구축팀 요청 |
| 7_experiment/SPiKE_supply_v2_학습_결과_보고서 | supply v2(수출 경로, 분기 사용자 추가) 첫 전체 실행의 기록: 학습 없는 규칙과의 비교, 점수가 높은 이유(분기 사용자), 기업 사용자의 품목 안 순위, 데이터 품질, 구축팀 요청 |
| 7_experiment/SPiKE_supplement_v1_학습_결과_보고서 | 영양제 추천 도메인 supplement 첫 전체 실행의 기록 (supplement 실험의 기준): 정한 것(사용자 10건·상품 5건 기준, 구축팀 도메인 파일), 결과와 인기순 비교, 상담 권유 문장, 추천 특성, 전체 데이터에 필요한 GPU |
| 7_experiment/SPiKE_supplement_v2_학습_결과_보고서 | supplement v2(구축팀 KG 정리, 도메인 파일 v2) 실행의 기록 (supplement v2 실험의 기준): 정한 것(관계 14개 모두 학습), v1과 같은 분할로 짝지은 비교와 seed 반복으로 본 흔들림, 이미 산 브랜드·새 브랜드와 인기 구간별 적중, 상담 권유 문장과 단어 제한, 구축팀에 보낸 벡터(aux·인코더 벡터 포함) |
| 7_experiment/SPiKE_supplement_텍스트_제거_실험_보고서 | supplement v2에서 텍스트 학습을 끈 실험(구축팀 요청 7)의 기록: seed 2개씩 켬 · 끔 비교와 판단, 학습 곡선, 추천의 다양성 · 인기 쏠림, 이미 산 브랜드 · 새 브랜드 적중, 상품 텍스트가 담은 정보, 구축팀에 줄 답과 다음 실험 후보 |
| 7_experiment/SPiKE_poetry_v2_학습_결과_보고서 | 시집 추천 도메인 poetry(Goodreads) 첫 전체 실행의 기록 (poetry 실험의 기준): v1에서 멈춘 이유와 v2, 결과와 인기순·학습 없는 규칙 비교, 리뷰 없는 책의 "정보가 없다" 프로필, 비슷한 책 연결, 추천 특성 |
| 7_experiment/SPiKE_vehicle_market_시간순서_평가_설계서 | vehicle_market(시장별로 다음 분기에 수입이 늘 차종×원산지 맞히기)를 시간 순서로 평가하는 설계 (Step 7): 시간으로 자르기와 두 번 학습, 검증 지표와 고른 이유, 누수 점검, 자료 폴더, 제거 실험, 콜드 스타트, 채점, 2026Q4 운영 추천, 구현 스텝과 커밋 |
| 7_experiment/SPiKE_vehicle_market_시간순서_평가_결과_보고서 | vehicle_market 시간 순서 평가의 결과 (Step 7): 학습 설정 시험과 이력 기간, 기준선·구축팀 LightGBM 비교와 추세 목표를 넘지 못한 이유, 분기별, 현대·기아 후보, 콜드 스타트 두 방법, 제거 실험과 (가), 누수 점검, 2026Q4 운영 추천의 한계, 정한 것과 다음 실험 후보 |
| 7_experiment/SPiKE_wine_v1_학습_결과_보고서 | 개인 맞춤 와인 추천 도메인 wine 첫 전체 실행의 기록 (wine 실험의 기준): 받은 형식의 변환, 시간 순서 분할(`--time-split`)과 숫자 누수, 정한 것(배경지식 채우기를 뺀 도메인 파일, 최근 순 프로필), seed 2개의 결과와 인기순 비교, 사용자 그룹별 · WineEnthusiast 매칭 단계별 분석, 인기 쏠림, 설명서 요청 중 하지 않은 것과 다음 실험 후보 |
| 7_experiment/SPiKE_wine_v2_학습_결과_보고서 | 구축팀 wine 마지막 요청의 기록: 1순위 신규 사용자 실험 (사용자 759명을 빼고 학습, spike_foldin · spike_native · hybrid와 앱 방식 비교, 계산 시간, spike_native 가능 여부), 2순위 WineEnthusiast 제외 비교 (전체 · 사용자별 짝 비교, 매칭 단계별, 추천이 좁아지는 이유), 구축팀에 줄 결과, 다음 실험 후보 |
| 7_experiment/SPiKE_comics_v1_학습_결과_보고서 | 만화 추천 도메인 comics(Goodreads, 시리즈 단위) 첫 전체 실행의 기록 (comics 실험의 기준): 정한 것(무작위 분할, 배경지식 채우기를 남긴 도메인 파일), 결과와 인기순 · 학습 없는 규칙 비교, 비슷한 책 연결, 배경지식의 틀린 사실, 추천 특성(인기 쏠림, 같은 작가 · 프랜차이즈), 시리즈와 단행본, 구축팀에 보낸 벡터, 다음 실험 후보 |
| SPiKE_데이터_디렉토리_규약 | data/ 폴더 구조 |
| SPiKE_개선_사항 | 추후 과제, 알려진 한계, 구축팀 데이터 개선 요청 (계속 갱신) |
