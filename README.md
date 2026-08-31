# poom

로컬 Ollama 모델에 하네스를 씌운 워커 CLI. 상위 에이전트(Claude Code)가 원문을 컨텍스트에
올리지 않고 반복 작업을 위임하기 위한 도구.

**규칙 0: 입력 원문은 절대 stdout으로 나가지 않는다.** 출력은 검증을 통과한 구조화 결과뿐.

## 현재 상태

- Phase 0 계측 완료, 스키마 게이트 통과
- Phase 1 `commit` / `extract` / `classify` 구현 및 Ollama 스모크 테스트 완료
- Phase 2 워커별 골든셋 20개와 회귀 감지 완료
- Phase 3 source-free JSONL 호출 로그와 최근 통계 완료

## 요구사항

- Ollama (`http://localhost:11434`), 기본 모델 `qwen2.5-coder:14b`
- Python 3, 표준 라이브러리 + `requests`

환경변수: `POOM_MODEL`, `POOM_HOST`, `POOM_TIMEOUT`, `POOM_MAX_CTX`, `POOM_KEEP_ALIVE`,
`POOM_LOG`

## 설치

개발 중인 현재 폴더를 editable 설치하면 어느 Git 저장소에서든 `poom` 명령을 쓸 수 있다.

```powershell
python -m pip install -e D:\Projects\Poom
poom --help
```

제거:

```powershell
python -m pip uninstall poom-local
```

## 사용법

```bash
poom bench -n 100 --sizes 1,5,20,50
poom commit
poom commit --json
poom extract report.txt --schema report.schema.json
poom classify abstract.txt --labels include,exclude
poom classify abstract.txt --labels include,exclude --bias recall --threshold 0.85
poom test
poom stats
```

`bench --fewshot` 은 few-shot 프롬프트 변형을 같은 방식으로 계측한다.
`--gate` 미만이면 exit 1.

Phase 1 워커는 검증자 통과 전까지 결과를 출력하지 않는다. 1차부터 Phase 0에서 검증한
few-shot 2개를 사용하고, 실패 시 2차에서 워커별 교정 지시를 추가한다. 다시 실패하면
입력을 반으로 나눠 처리하고 결정적 규칙으로 병합한다. 동일 프롬프트 재전송은 하지 않는다.

### 워커별 검증

| 워커 | 코드 검증 | 낮은 신뢰도 |
|---|---|---|
| `commit` | 10~72자, 한 줄, 따옴표/백틱 시작 금지 | `< 0.60` → `ESCALATE` |
| `extract` | 스키마 + 모든 문자열의 원문 literal substring 여부 | 해당 없음 |
| `classify` | 대소문자 무시 후 허용 라벨과 정확히 일치 | 기본 `< 0.70` → `ESCALATE` |

`classify --bias recall`은 첫 라벨을 포함/유지 라벨로 취급한다. 애매하면 첫 라벨을 반환하고,
다른 라벨의 confidence가 `--threshold`보다 낮으면 배제하지 않고 `ESCALATE`한다.

## Phase 2 결과 (qwen2.5-coder:14b, 2026-08-26)

| 워커 | 골든셋 통과율 |
|---|---|
| `commit` | **100.0% (20/20)** |
| `extract` | **100.0% (20/20)** |
| `classify` | **100.0% (20/20)** |

`poom test`는 현재 결과를 `~/.poom/test-last.json`과 비교한다. 워커 통과율이 90% 미만이거나
직전 실행 대비 10%p 이상 하락하면 exit 1이다. commit은 문구 전체 일치 대신 허용 가능한
Conventional Commit type과 필수 의미 키워드를 검사하고, extract/classify는 기대값과 정확히 비교한다.

## Phase 3 관측

각 워커 호출은 기본적으로 `~/.poom/log.jsonl`에 기록된다. 로그 필드는 타임스탬프, 워커,
입력 바이트, 시도 횟수, 최종 코드, 지연뿐이며 원문·프롬프트·모델 응답은 기록하지 않는다.
`POOM_LOG`로 위치를 바꿀 수 있다. `poom stats --days 7`은 워커별 성공률, 평균 지연,
재시도 분포를 출력한다.

## Phase 0 결과 (qwen2.5-coder:14b Q4_K_M, 100회)

| 지표 | 값 |
|---|---|
| JSON 파싱 성공률 | 100.0% (100/100) |
| 스키마 통과율 | **100.0% (100/100)** — 게이트 90% PASS |
| 검증자 통과율 (commit 규칙) | 72.0% (72/100) → few-shot 시 100% (30/30) |
| 지연 평균 / p95 | 6633 ms / 7330 ms |
| prefill 평균 / 생성 평균 | 661 ms / 3627 ms |

유일한 검증자 실패 모드는 **메시지 길이 72자 초과**(최대 83자). 개행·백틱·confidence 위반은 0건.
few-shot 예시 2개를 붙이면 최대 69자로 내려가고 실패가 사라진다.

### prefill 스케일링

| 입력 | prompt tok | num_ctx | prefill | wall | prefill tok/s |
|---|---|---|---|---|---|
| 1KB | 546 | 4096 | 126 ms | 6.2 s | 4,349 |
| 5KB | 1890 | 4096 | 135 ms | 6.2 s | 14,021 |
| 20KB | 7047 | 8192 | 236 ms | 8.0 s | 29,869 |
| 50KB | 17419 | 32768 | 829 ms | 23.2 s | 21,022 |

prefill 자체는 싸다(0.015 s/KB). 벽시계 비용은 고정 생성비(~3.6 s)와 긴 컨텍스트에서의
디코드 감속이 지배한다. 20KB→50KB 구간에서 비용이 초선형으로 튄다(0.5 s/KB).

- 벽시계 비용 모델: `t(S) = 4.13 s + 0.357 s/KB · S`
- **권장 위임 임계값 ≈ 12 KB** (Ollama 시간식의 고정비 = 한계비가 되는 지점,
  상위 에이전트 컨텍스트 약 4.2k 토큰 절약). 상위 에이전트 직접 처리 비용을 함께 잰
  엄밀한 손익분기는 아니므로 운영 초기 추정값으로 취급한다.

## 상위 에이전트용 분기표

| 조건 | 행동 |
|---|---|
| git commit 직전 | `poom commit` |
| 파일 > 12KB && 분류/추출 목적 | poom 사용, 원문 읽지 말 것 |
| 파일 < 12KB | 직접 읽는 편이 빠름 |
| 파일 > 50KB | 청킹 후 위임 (단일 패스는 초선형 비용) |
| 코드 작성·수정·설계 | 직접 처리 (위임 금지) |
| exit 2 or 3 | 직접 처리로 폴백 |

## 에러코드

| code | 의미 | exit |
|---|---|---|
| OK | 성공 | 0 |
| SCHEMA_FAIL | 3회 시도 후 스키마 미충족 | 2 |
| ESCALATE | 검증 통과했으나 confidence 낮음 | 3 |
| NO_INPUT | 입력 없음 | 4 |
| OLLAMA_DOWN | 서버 연결 실패 | 5 |

## 구조

```
poom/
  cli.py          인자 파싱, 라우팅
  runner.py       Ollama 호출 + 공통 재시도 정책
  validators.py   JSON Schema 서브셋 검사기 + 워커별 검증자
  bench.py        Phase 0 계측
  regression.py   Phase 2 골든셋 실행 + 회귀 감지
  observability.py Phase 3 JSONL 로그 + stats
  errors.py       에러코드 ↔ exit code
  prompts/        프롬프트 (코드에서 분리)
  workers/        commit / extract / classify
  golden/         워커별 20개 입력 + 기대 출력
tests/
  test_phase1.py  모델 호출 없는 정책·검증자 단위 테스트
  test_phase23.py 골든셋 형식·회귀 matcher·로그 단위 테스트
```
