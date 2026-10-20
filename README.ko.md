# poom

[English](README.md) · **한국어**

로컬 Ollama 모델에 하네스를 씌운 워커 CLI. 상위 에이전트(Claude Code)가 원문을 컨텍스트에
올리지 않고 반복 작업을 위임하기 위한 도구.

**규칙 0: 입력 원문은 절대 stdout으로 나가지 않는다.** 출력은 검증을 통과한 구조화 결과뿐.

## 현재 상태

- Phase 0 계측 완료, 스키마 게이트 통과
- Phase 1 `commit` / `extract` / `classify` 구현 및 Ollama 스모크 테스트 완료
- Phase 2 워커별 골든셋 20개와 회귀 감지 완료
- Phase 3 source-free JSONL 호출 로그와 최근 통계 완료
- Phase 4 안전한 기준선 승격, 피드백, shadow 라우터, 감사 리포트 완료

## 요구사항

- Ollama (`http://localhost:11434`), 기본 모델 `qwen2.5-coder:14b`
- Python 3, 표준 라이브러리 + `requests`

환경변수: `POOM_MODEL`, `POOM_HOST`, `POOM_TIMEOUT`, `POOM_MAX_CTX`, `POOM_KEEP_ALIVE`,
`POOM_LOG`, `POOM_FEEDBACK`, `POOM_ROUTER_LOG`, `POOM_ROUTER_MODE`

## 설치

개발 중에는 editable 설치, 운영에는 버전 고정 휠 설치를 권장한다.

```bash
git clone https://github.com/jasonwpgml/poom
python -m pip install -e ./poom
poom --help

# 운영/복구: GitHub Releases에서 받은 고정 휠 설치
python -m pip install --force-reinstall --no-deps poom_local-0.4.0-py3-none-any.whl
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
poom route extract report.txt --schema report.schema.json
poom feedback --last --worker extract --outcome accept
poom audit --days 30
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
모든 게이트를 통과한 실행만 `test-last.json`으로 승격된다. 실패 실행은
`test-candidate.json`과 `~/.poom/test-runs/` 이력에 남아 기준선을 덮어쓰지 않는다.

## Phase 3 관측

각 워커 호출은 기본적으로 `~/.poom/log.jsonl`에 기록된다. v2 로그에는 event ID, Poom/Ollama/
모델 버전·digest, 정적 프롬프트/스키마 hash, 토큰 수, context, failure mode가 추가된다.
원문·완성 프롬프트·모델 응답은 기록하지 않는다. `poom feedback`은 accept/edit/reject 등의
통제된 라벨만 `~/.poom/feedback.jsonl`에 연결한다. 따라서 `OK`(구조 검증 성공)와 실제 작업
정확도를 분리해서 볼 수 있다.

## 자동 라우팅

`poom route`는 모델을 호출하지 않는 결정적 정책이다. 기본 `shadow` 모드에서는 추천과 이유만
기록하고 실제 행동은 항상 `DIRECT`다. 20~50KB이면서 명시적 스키마/라벨이 있는 추출·분류,
또는 staged commit 초안만 추천한다. 코드 수정·디버깅·설계는 라우터 입력 자체가 아니다.

```powershell
$env:POOM_ROUTER_MODE = "shadow" # 기본, 권장
$env:POOM_ROUTER_MODE = "auto"   # 실제 위임; 피드백 검증 후 수동 승격
```

Codex 사용자 스킬은 `~/.codex/skills/poom-router`에 설치되며 원본은
`skills/poom-router`로 버전 관리된다. `action`이
`USE_POOM`일 때만 워커를 호출하고, exit 2~5면 상위 에이전트로 폴백한다.

## Phase 0 결과 (qwen2.5-coder:14b Q4_K_M, 100회)

원자료와 필드 설명은 [`experiments/`](experiments/README.md)에 있다(CC BY 4.0, 출처 표기 필수).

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
| 명시적 계약 + 20~50KB 분류/추출 | shadow 추천; 검증 후 auto 위임 |
| 파일 < 20KB | 직접 처리 (보수적 운영 기준) |
| 파일 > 50KB | 직접 검토/별도 청킹 설계 |
| 코드 작성·수정·설계 | 직접 처리 (위임 금지) |
| exit 2 or 3 | 직접 처리로 폴백 |

## 개선·되돌리기

`poom audit --days 30`은 원문 없는 실패·피드백·라우팅 집계를 JSON으로 출력한다. 강한
에이전트에는 이 리포트와 사용자가 승인한 익명/비공개 실패 사례만 제공해 변경안을 만들게 한다.
변경은 별도 Git 커밋에서 수행하고, 내장 골든셋과 저장소 밖 private holdout 모두 통과한 경우에만
새 기준선과 휠을 승격한다. Poom이 자기 프롬프트나 코드를 자동 수정하지는 않는다.

현재 보존점은 Git tag `v0.3.0`과 GitHub Release의 `poom_local-0.3.0-py3-none-any.whl`이다.
코드 롤백은 해당 tag에서 새 작업 브랜치를 만들고, 설치 롤백은 위 휠을 다시 설치하면 된다.
두 릴리스 휠의 무결성 값은 `RELEASES.sha256`에 기록된다.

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
  router.py       결정적 shadow/auto 라우팅
  audit.py        강한 에이전트용 source-free 개선 리포트
  errors.py       에러코드 ↔ exit code
  prompts/        프롬프트 (코드에서 분리)
  workers/        commit / extract / classify
  golden/         워커별 20개 입력 + 기대 출력
tests/
  test_phase1.py  모델 호출 없는 정책·검증자 단위 테스트
  test_phase23.py 골든셋 형식·회귀 matcher·로그 단위 테스트
```

## 출처 표기 (필수)

코드는 [Apache License 2.0](LICENSE), 실험 데이터(`experiments/`, `poom/golden/`)는
[CC BY 4.0](experiments/LICENSE)으로 공개한다. 상업적 이용을 포함해 자유롭게 쓰고 고칠 수 있지만,
**어떤 형태로 쓰든 출처를 반드시 밝혀야 한다.**

- 코드를 복사하거나 파생 작업을 배포할 때는 [`NOTICE`](NOTICE) 파일을 함께 유지한다.
- README·문서·논문·블로그 등에 다음처럼 출처를 적는다.

  > [Poom](https://github.com/jasonwpgml/poom) by Jason ([@jasonwpgml](https://github.com/jasonwpgml))

- 논문·보고서 인용은 GitHub의 **Cite this repository** 버튼([`CITATION.cff`](CITATION.cff))이나
  [`experiments/README.md`](experiments/README.md#how-to-cite)의 BibTeX를 쓴다.

## 라이선스

코드 [Apache-2.0](LICENSE), 데이터 [CC BY 4.0](experiments/LICENSE) © 2026 Jason ([@jasonwpgml](https://github.com/jasonwpgml)). [NOTICE](NOTICE) 참고.
