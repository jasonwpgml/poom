# 품 (poom) — 로컬 LLM 워커 CLI 구현 지시서

이 문서를 Claude Code에 그대로 붙여넣을 것.

---

## 역할

너는 `poom`이라는 CLI 도구를 만든다. 로컬 Ollama 모델에 하네스를 씌워서, 상위 에이전트(Claude Code)가 토큰을 태우지 않고 반복 작업을 위임할 수 있게 하는 도구다.

## 절대 제약 (위반 시 설계 실패)

1. **원문을 stdout에 절대 출력하지 않는다.** 입력 파일 내용이 상위 에이전트 컨텍스트로 새면 이 도구의 존재 이유가 사라진다. 출력은 항상 구조화된 결과만.
2. **모든 워커는 검증자를 가진다.** LLM 출력을 코드로 판정할 수 없으면 그 워커는 만들지 않는다.
3. **자율성 0.** 워커는 루프를 돌지 않는다. 입력 → 처리 → 출력, 단일 패스. 툴 호출·계획·멀티스텝 금지.
4. **실패는 조용히 넘어가지 않는다.** 빈 결과 대신 명시적 에러코드로 종료한다.
5. `temperature=0`, Ollama `format` 파라미터로 JSON 스키마 강제.

## 환경

- Ollama HTTP API (`http://localhost:11434`)
- 기본 모델: 환경변수 `POOM_MODEL`, 기본값 `qwen2.5-coder:14b`
- Python 3, 표준 라이브러리 + `requests`만. 프레임워크 금지(LangChain 등 쓰지 말 것)

---

## Phase 0 — 계측 먼저 (반드시 이것부터)

**워커를 만들기 전에** `poom bench` 를 구현한다.

- 동일 프롬프트 + 스키마로 100회 호출
- 측정: JSON 파싱 성공률 / 스키마 통과율 / 평균 지연 / p95 지연
- 입력 크기 1KB, 5KB, 20KB, 50KB 각각에 대해 prefill 시간 측정
- 결과를 표로 출력

**게이트: 스키마 통과율이 90% 미만이면 거기서 멈추고 보고할 것.** 그 상태로 Phase 1 진행하면 상위 에이전트가 워커를 신뢰하지 않게 되어 전체가 무용지물이 된다. 이 경우 대안(더 높은 quant, few-shot 추가, 더 작은 스키마)을 제안하라.

prefill 측정 결과에서 **손익분기 파일 크기**를 산출해 보고할 것. 이 값이 나중에 스킬 분기표의 임계값이 된다.

---

## Phase 1 — 워커 3개

각 워커는 아래 공통 구조를 따른다.

```
입력 → 프롬프트 조립 → Ollama 호출(format 강제, temp 0)
     → JSON 파싱 → 검증자 → 성공 시 출력 / 실패 시 재시도 정책
```

### 재시도 정책 (공통)

| 시도 | 변경 사항 |
|---|---|
| 1차 실패 | few-shot 예시 2개를 프롬프트에 추가해 재시도 |
| 2차 실패 | 입력을 반으로 청킹해 개별 처리 후 병합 |
| 3차 실패 | 포기. `exit 3` + `{"error":"ESCALATE","reason":...}` |

같은 프롬프트로 그냥 재시도하는 것은 금지. 무언가를 바꿔야 한다.

### 에러코드

| code | 의미 | exit |
|---|---|---|
| OK | 성공 | 0 |
| SCHEMA_FAIL | 3회 시도 후 스키마 미충족 | 2 |
| ESCALATE | 검증 통과했으나 confidence 낮음 | 3 |
| NO_INPUT | 입력 없음 | 4 |
| OLLAMA_DOWN | 서버 연결 실패 | 5 |

상위 에이전트가 exit code만 보고 다음 행동을 정할 수 있어야 한다.

---

### 워커 1: `poom commit`

**동작**: `git diff --cached` → 커밋 메시지 1줄

**스키마**
```json
{"type":"object",
 "properties":{
   "message":{"type":"string"},
   "confidence":{"type":"number"}},
 "required":["message","confidence"]}
```

**검증자**
- `message` 길이 10~72자
- 개행 없음
- 백틱/따옴표로 시작하지 않음 (모델이 코드블록 흉내내는 실패 모드)
- `confidence < 0.6` → ESCALATE

**출력**: 메시지 문자열만 stdout. `--json` 플래그 시 전체 객체.
**주의**: 커밋은 하지 않는다. 메시지만 출력한다. 커밋 여부는 사람/상위 에이전트가 결정.

---

### 워커 2: `poom extract`

**동작**: `poom extract <path> --schema <schema.json>` → 문서에서 구조화 데이터 추출

**검증자 (이게 이 워커의 핵심)**
- 추출된 모든 문자열 값이 **원문에 literal substring으로 존재하는지 확인**
- 하나라도 없으면 환각으로 간주, 재시도
- 3회 실패 시 SCHEMA_FAIL

이 검증은 타협하지 말 것. 이 워커의 가치가 여기서 나온다.

**출력**: JSON만.

---

### 워커 3: `poom classify`

**동작**: `poom classify <path> --labels a,b,c` → 단일 라벨

**스키마**
```json
{"type":"object",
 "properties":{
   "label":{"type":"string"},
   "confidence":{"type":"number"}},
 "required":["label","confidence"]}
```

**검증자**
- `label`이 `--labels` 집합에 정확히 포함되는지 (대소문자 무시, 공백 trim)
- 미포함 시 재시도
- `confidence < 0.7` → ESCALATE

**출력**: 라벨 문자열만.

**추가 옵션 `--bias recall`**

1차 필터 용도(예: 논문 초록 스크리닝)에서 쓴다. 거짓 배제(FN)는 로그에도 안 남아 아무도 모르는 실패이므로, 이 모드에서는 정확도를 포기하고 재현율을 산다.

- 애매하면 첫 번째 라벨(포함 쪽)로 판정
- `--threshold` 미만이면 배제가 아니라 **ESCALATE(exit 3)**
- 목표를 "정확한 분류"가 아니라 "명백한 것만 걷어내기"로 낮출 것. 프롬프트에도 이 의도를 명시한다.

```
poom classify <path> --labels include,exclude --bias recall --threshold 0.85
```

---

## Phase 2 — 골든셋과 회귀

각 워커마다 `golden/<worker>/` 에 케이스 20개 (입력 + 기대 출력).

`poom test` 구현:
- 전 워커 골든셋 실행
- 워커별 통과율 출력
- 이전 실행 결과와 비교해 회귀 표시
- 통과율이 직전 대비 10%p 이상 하락하면 exit 1

**골든셋 없는 워커는 추가하지 않는다.** 모델이나 Ollama 버전이 바뀌면 프롬프트가 조용히 썩는데, 회귀 감지 수단이 없으면 알 방법이 없다.

## Phase 3 — 관측

모든 호출을 `~/.poom/log.jsonl` 에 기록: 타임스탬프, 워커, 입력 크기, 시도 횟수, 최종 코드, 지연.

`poom stats` — 최근 7일 워커별 성공률/평균 지연/재시도 분포.

---

## 구조

```
poom/
  cli.py          # 인자 파싱, 라우팅
  runner.py       # Ollama 호출 + 재시도 정책 (공통)
  validators.py   # 검증자 모음
  workers/
    commit.py
    extract.py
    classify.py
  prompts/        # 프롬프트는 코드에서 분리, 파일로 관리
    commit.txt
    extract.txt
    classify.txt
  golden/
```

프롬프트를 파이썬 문자열에 하드코딩하지 말 것. 튜닝 시 diff가 지저분해지고 버전 관리가 안 된다.

---

## 하지 말 것

- 워커를 4개 이상 만들지 말 것. 유지보수 비용이 절감분을 먹는다.
- `refactor`, `review`, `plan`, `research` 워커를 만들지 말 것. 검증자를 코드로 짤 수 없다.
- 워커 안에서 다른 워커를 호출하지 말 것. 체이닝은 상위 에이전트의 몫.
- 스트리밍 출력 금지. 결과는 검증 후 한 번에.

---

## 완료 기준

1. `poom bench` 결과표 + 손익분기 파일 크기 산출
2. 워커 3개 동작, 각각 골든셋 20개 통과율 ≥ 90%
3. `poom test` / `poom stats` 동작
4. README에 상위 에이전트용 **분기표** 포함:

```
| 조건 | 행동 |
|---|---|
| git commit 직전 | poom commit |
| 파일 > (손익분기값) && 분류/추출 목적 | poom 사용, 원문 읽지 말 것 |
| 코드 작성·수정·설계 | 직접 처리 (위임 금지) |
| exit 2 or 3 | 직접 처리로 폴백 |
```

---

## 진행 방식

Phase 0을 먼저 완료하고 **결과를 보고한 뒤 멈춰라.** 통과율과 손익분기값을 확인하고 나서 Phase 1 진행 여부를 결정한다.
