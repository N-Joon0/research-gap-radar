# Research Gap Radar — Final System Design Document (v3)

> **이름/범용화 변경 반영 (이 문서의 이전 표기보다 우선):** 프로젝트명 `research-gap-radar`, 패키지 `src/gap_radar/`, CLI 엔트리포인트 `gap-radar`. 도메인 특화 추출 필드(`apr_stage`, `approach`, `target_lang`, `benchmarks` 등)는 코드에 하드코딩하지 않고 `interests.yaml`의 `extraction_fields`에서 읽는다. **APR은 이 도구의 첫 번째 프로필(예시 도메인)**이다.

> **목적:** Assignment #2 (*AI for My Research: Build Something You Would Actually Use*) 제출 및 실제 APR(Automated Program Repair) 연구에 장기 활용하기 위한 최종 설계 확정안  
> **핵심 원칙:** 코드는 **단독 실행 가능한 코어 CLI**에 집중하여 평가자 재현성을 보장하고, 실제 사용 및 시연 영상에서는 **파일/폴더 기반 인터페이스**로 Zotero · Obsidian · Google Drive가 맞물려 동작하는 실사용 워크플로우를 구현한다.

---

## 1. 범위 분리 전략 (2-Layer Scope)

과제 평가 기준("복잡한 아키텍처보다 실질적으로 유용한 작은 도구", 보고서 3~5쪽, 영상 3~5분)과 장기 사용 목표를 동시에 만족시키기 위해 범위를 두 층으로 명확히 분리한다.

### Layer 1: 과제 제출 범위 (보고서 · 시연 영상에서 주장하는 범위)
* **코어 CLI (`gap-radar`):** Zotero/Obsidian 없이도 단독 실행 및 재현 가능
  * `import-bib`: Zotero Better BibTeX `.bib` 임포트, 중복 제거, OpenAlex/Semantic Scholar 초록 자동 보강(`abstract_missing` 예외 처리 포함)
  * `ingest`: 수작업으로 확보한 PDF(파일명 = citekey)의 전문 텍스트 추출 및 섹션 분리. **`limitations` 추출과 `gap` 분석의 기본 입력**이며, 초록 기반(`import-bib`)은 대량 필터링/추천용
  * `extract`: LLM 기반 구조화 정보 추출(JSON) + 원문 근거 문장(`evidence`) 자동 문자열 검증
  * `recommend` / `decide` / `sync-decisions`: On-demand 추천 큐(WIP=1 규칙, `config.yaml` 쿨다운 설정, `add`/`skip`/`later` 결정 로그 저장 및 few-shot 피드백 설계). 평가용으로 후보 풀 파일을 입력받는 오프라인 모드(`--pool`) 포함
  * `gap`: 누적 코퍼스 + `my_context.md` 기반 Limitation 클러스터링(전문 기반 레코드 우선) 및 `interests.yaml`에서 `coverage_axis: true`로 지정한 추출 필드들의 조합(예: APR 프로필의 `apr_stage × approach × benchmarks × target_lang`) 커버리지 빈칸 분석으로 근거 논문 ID가 포함된 Gap 가설 생성
  * `novelty`: 내 연구 아이디어(일반화 버전)와 기존 코퍼스 간 의미적 중복/차별점 분석
  * `eval`: Track 1 회고 실험 및 챗봇 baseline 결과 자동 집계 스크립트
* **파일/폴더 기반 워크플로우 연결 (별도 연동 API 코드 없음):**
  * **Zotero → CLI:** Better BibTeX로 내보낸 `.bib` 파일을 `import-bib` 입력으로 사용
  * **Google Drive → CLI:** 로컬에 동기화된 Google Drive 폴더 경로를 `config.yaml`의 `papers_inbox/`로 지정. PDF 파일명을 `.bib`의 citekey(`<citekey>.pdf`)로 통일해 `ingest`가 레코드와 자동으로 짝짓는다
  * **CLI → Obsidian:** 코어가 지정된 Obsidian Vault 폴더에 논문 노트, 추천 노트(`decision` frontmatter UI 포함), Gap/Novelty 리포트 `.md` 파일을 직접 생성 (Dataview Literature Matrix 활용). 사용자가 쓴 메모를 덮어쓰지 않도록 도구 관리 구역만 갱신한다(§4.6)

### Layer 2: 개인 장기 로드맵 (보고서 Q4 Future Work로만 언급)
* `pyzotero` 기반 Zotero 양방향 자동 등록 및 하이라이트 연동
* Linux `rclone` 자동 동기화 및 GitHub Actions 기반 일일 스케줄 실행
* 후보 풀 30일 자동 만료, Semantic Scholar 인용 꼬리물기(Snowballing), DBLP 학회 논문 보강
* Claude Code + `CLAUDE.md` + Zotero MCP 대화형 위키 편집, Pandoc 초안 변환 파이프라인

---

## 2. Motivation & LLM 핵심 역할 (R1, R2, R4)

### 2.1 해결하려는 연구 문제 (R1)
APR(특히 Runtime/Dynamic Patching, Patch Validation/Overfitting, Fault Localization) 분야에서 연구자가 반복하는 4가지 병목을 해결한다.
1. **탐색 부담:** arXiv `cs.SE` 및 주요 학회에서 쏟아지는 논문 중 내 연구와 관련된 것만 선별하는 비용
2. **비교 비용:** 논문마다 다른 벤치마크(Defects4J, SWE-bench 등), 언어, 접근법, 한계점을 매번 다시 읽고 표로 정리하는 작업
3. **Research Gap 파악의 한계:** 수십 편의 `Limitations` / `Threats to Validity`를 종합해 미해결 공백을 찾는 과정이 기억에 의존함
4. **Novelty 검증 비용:** 새 아이디어가 기존 선행연구와 얼마나 겹치는지 매번 수작업으로 대조해야 함

### 2.2 LLM이 필수인 이유 (R2: LLM 제거 테스트)
LLM을 제거하면 단순 서지 목록과 키워드 검색만 남으며 아래 핵심 기능이 불가능하다.
* 비정형 논문 텍스트(초록/본문)를 고정된 APR 스키마로 구조화 추출
* 표현이 다른 여러 논문의 한계점(Limitation)을 의미 기반으로 클러스터링하고 근거 기반 Gap 가설 도출
* 연구자 맥락(`my_context.md`)과 과거 결정 로그를 반영한 맞춤형 추천 및 아이디어 Novelty 판정

### 2.3 일반 챗봇 대비 추가 가치 (R4)
| 비교 항목 | 일반 챗봇 (ChatGPT/Claude 웹) | Research Gap Radar |
| :--- | :--- | :--- |
| **지식 누적 & 비교** | 대화마다 휘발, 표 정리 수작업 | 고정 스키마 누적 → Obsidian Dataview 비교표 자동 갱신 |
| **개인 맥락 유지** | 매번 내 연구 설명과 논문 재입력 | `my_context.md` + 과거 `add`/`skip` 결정 로그 자동 주입 |
| **환각 통제 & 검증** | 출처/인용 문장 환각 빈번 | 원문 `evidence` 문장 강제 + 코드 레벨 문자열 존재 여부 자동 검증 |
| **정보 과부하 방지** | 사용자가 직접 검색 후 질문 | WIP=1(결정 전 새 추천 정지) 기반의 통제된 Pull 방식 추천 |
| **워크플로우 통합** | 복붙 필요 | Zotero(`.bib`) · Drive(`papers_inbox/`) · Obsidian(`.md`) 폴더 직결 |

---

## 3. 시스템 아키텍처

### 3.1 코어 데이터 파이프라인

```mermaid
graph TD
    subgraph "입력 경로 (파일/폴더 기반)"
        BIB[Zotero Better BibTeX .bib] --> IB[import-bib<br/>중복 제거 + OpenAlex/S2 초록 보강]
        PDF[Google Drive papers_inbox/<br/>수작업 확보 PDF · citekey.pdf] --> ING[ingest<br/>섹션별 본문 텍스트 추출]
        ARX[arXiv API cs.SE<br/>저빈도 · 캐시] --> REC[recommend<br/>WIP=1 · 맥락/로그 반영]
        POOL[후보 풀 파일<br/>평가용 오프라인 모드] --> REC
        REC --> DEC{Obsidian Frontmatter<br/>또는 CLI decide}
        DEC -->|add| ING
        DEC -->|skip / later| LOG[(state.json<br/>결정 로그)]
    end

    IB --> EXT[extract<br/>LLM 구조화 추출 + 근거 검증]
    ING --> EXT
    EXT --> DB[(corpus.jsonl)]
    EXT --> OB1[Obsidian Vault<br/>10_Literature/*.md]
    REC --> OB2[Obsidian Vault<br/>00_Inbox/Rec_*.md]

    DB --> GAP[gap<br/>Limitation 클러스터링 + 커버리지 빈칸 · Gap 가설]
    DB --> NOV[novelty<br/>아이디어 중복/차별점 판정]
    CTX[my_context.md<br/>일반화된 연구 맥락] --> REC
    CTX --> GAP
    CTX --> NOV

    GAP --> OB3[Obsidian Vault<br/>reports/gap_*.md]
    NOV --> OB4[Obsidian Vault<br/>reports/novelty_*.md]
```

### 3.2 모듈 및 레포지토리 구조

```text
research-gap-radar/
├── README.md                      # 설치, 실행 예시, --replay 재현 가이드
├── DESIGN.md                      # 최종 설계 문서 (본 문서)
├── pyproject.toml                 # 의존성 및 CLI 엔트리포인트 (gap-radar)
├── .env.example                   # GEMINI_API_KEY 등 환경변수 템플릿
├── .gitignore                     # papers_inbox/* (.gitkeep 제외), data/private/, 실제 my_context.md, 개인 노트, .env 제외
├── config.example.yaml            # 경로(inbox, vault), 쿨다운, 모델, 어댑터 on/off
├── interests.example.yaml         # 도메인 프로필: 관심 토픽/키워드 + extraction_fields (예시: APR)
├── papers_inbox/
│   └── .gitkeep                   # PDF는 커밋하지 않음 (<citekey>.pdf)
├── src/
│   └── gap_radar/
│       ├── __init__.py
│       ├── cli.py                 # CLI 명령어 진입점 (argparse / typer)
│       ├── config.py              # 설정 및 interests.yaml(extraction_fields 포함) 로더
│       ├── llm_client.py          # LLM 래퍼 (Gemini 기본, 캐시, --replay(미스 시 오류), 호출 상한)
│       ├── storage.py             # corpus.jsonl 및 state.json 읽기/쓰기
│       ├── import_bib.py          # .bib 파싱, 중복 제거, OpenAlex/S2 초록 보강
│       ├── ingest.py              # PDF 텍스트 추출, citekey 매칭, 섹션 분리 + 실패 시 폴백 (PyMuPDF 등)
│       ├── extract.py             # extraction_fields 기반 동적 스키마 구성 + 구조화 추출 + evidence/값 검증
│       ├── recommend.py           # arXiv 조회 또는 후보 풀 파일, WIP=1 상태 관리, 추천 생성, decide/sync-decisions 처리
│       ├── analyze.py             # gap 분석 및 novelty 판정
│       ├── obsidian_adapter.py    # Vault용 노트/리포트 생성(관리 구역 마커만 갱신) 및 frontmatter 파싱
│       └── eval_runner.py         # 회고 실험(KCSE + Hard Negative) 및 챗봇 baseline 자동 평가 스크립트
├── data/
│   └── sample/                    # [평가자 재현용 커밋 대상]
│       ├── sample_corpus.jsonl    # 오픈액세스 arXiv 논문 기반 샘플 코퍼스
│       ├── sample_my_context.md   # 일반화된 Runtime APR 연구 설명
│       ├── sample_cache.json      # --replay 모드용 사전 실행 캐시 (LLM 응답 + arXiv 조회 결과)
│       └── sample_refs.bib        # 테스트용 소규모 .bib 파일
└── reports/                       # 샘플 실행 결과 리포트 (gap/novelty 예시)
```

---

## 4. 핵심 기능 상세 설계

### 4.1 `import-bib` & 초록 자동 보강
* Zotero 7에서 Better BibTeX로 내보낸 `.bib` 파일을 파싱한다.
* **중복 제거 기준:** `DOI` → `arXiv ID` → 정규화된 `Title` 순으로 매칭.
* **초록 보강 파이프라인:** `.bib`에 `abstract` 필드가 비어 있으면 DOI/제목으로 **OpenAlex API → Semantic Scholar API** 순으로 조회하여 초록을 보강한다.
* **오매칭 및 실패 방지:**
  * 제목 매칭 시 유사도 임계값(예: 정규화 문자열 일치율 ≥ 0.90)을 통과한 경우만 채택한다.
  * 국문 논문, 비색인 학회 논문, 웹 문서 등으로 보강에 실패하면 `abstract_missing: true`, `source: "title-only"`로 표기하고 `extract`/`gap` 분석에서 제외하거나 별도 표기하여 환각을 원천 차단한다.

### 4.2 `ingest` (PDF 전문 추출)
* `config.yaml`에 지정된 `papers_inbox/`(로컬 Google Drive 동기화 폴더)의 PDF를 읽는다. **PDF는 수작업으로 확보**하며, 파일명은 `.bib`의 citekey(`<citekey>.pdf`)로 통일해 레코드와 자동으로 연결한다.
* `PyMuPDF(fitz)`로 텍스트를 추출하고 정규표현식 기반으로 핵심 섹션(`Abstract`, `Introduction`, `Evaluation`, `Limitations`/`Threats to Validity`, `Conclusion`)을 분리한다. 2단 편집이나 비표준 섹션명으로 분리에 실패하면, 전문을 길이 제한해서 LLM에 넘기는 **폴백**을 쓰고 `section_parse: failed`로 기록한다.
* 텍스트는 NFKC 정규화, 줄 끝 하이픈 제거, 합자(ﬁ, ﬂ 등) 복원을 거쳐 저장한다 (근거 검증의 오탐 방지).
* **역할 분담:** 초록 기반(`abstract-only`)은 대량 필터링과 추천에, 전문 기반(`full-text`)은 `limitations` 추출과 `gap` 분석의 근거에 쓴다. 초록에는 한계점이 거의 나오지 않기 때문이다.
* PDF를 구하지 못한 논문(유료 등)은 `abstract-only`로 남기고, 전체 N편 중 전문 확보 비율(예: 14/18)을 보고서에 적는다. 초록 기반 대비 전문 기반 추출 품질의 차이는 시연과 보고서의 비교 소재로도 쓴다.

### 4.3 `extract` (구조화 추출 & 환각 방지 검증)
* **강제 스키마 (코퍼스 레코드):**
```json
{
  "id": "arxiv:2501.xxxxx",
  "citekey": "Author2025RuntimeAPR",
  "title": "...",
  "year": 2025,
  "venue": "ICSE",
  "origin": "bib_import",
  "dataset": "kcse_positive",
  "source": "abstract-only",
  "abstract_missing": false,
  "fields": {
    "apr_stage": ["Patch_Validation", "Runtime_Patching"],
    "approach": ["LLM-based", "Agentic"],
    "target_lang": ["Java", "C/C++"],
    "benchmarks": ["Defects4J", "SWE-bench"]
  },
  "limitations": [
    {
      "text": "Requires manual specification of safe update points.",
      "evidence": "Our current prototype still relies on developer-annotated quiescent points.",
      "section": "Threats to Validity",
      "verified": true
    }
  ],
  "schema_version": 1,
  "extraction_schema_hash": "<extraction_fields 정의의 해시>",
  "model": "<config로 지정한 모델명>"
}
```
* **고정(도메인 무관) 필드:** `id`, `citekey`, `title`, `year`, `venue`, `origin`, `dataset`, `source`, `abstract_missing`, `limitations`, `schema_version`, `model`. 
* **도메인 필드는 `fields` 아래에만 둔다.** 키 이름과 허용 값은 코드가 아니라 `interests.yaml`의 `extraction_fields`가 정의한다 (§4.3.1). 위 예시의 `apr_stage` 등은 APR 프로필의 예시일 뿐이다.
* `extraction_schema_hash`로 필드 정의가 바뀐 시점을 알 수 있어, 정의 변경 후 해당 레코드만 재추출할 수 있다.
* `dataset`: `kcse_positive` / `hard_negative` / `current_runtime_apr` 등으로 평가용과 시연용 레코드를 구분해 정답 누출과 데이터 혼합을 막는다.
* `section`은 `full-text` 레코드에서만 의미가 있다. `abstract-only` 레코드는 한계점이 원문에 없으면 `"not_stated"`가 된다.
* **코드 기반 근거 검증:**
  * 원문에 없는 필드는 추측하지 않고 `"not_stated"`를 반환하도록 프롬프트에 명시한다.
  * `limitations[].evidence` 문장이 실제 입력 텍스트(NFKC 정규화, 공백/줄바꿈/하이픈 정규화 후)에 부분 문자열로 존재하는지 코드로 검사하여 `verified: true/false`를 자동 부여한다.
  * `verify: mention`으로 지정된 필드(APR 프로필에서는 `benchmarks`, `target_lang` 등)는 **추출된 값(또는 `aliases`)이 원문에 등장하는지** 값 단위로 검사한다 (거의 비용 없이 환각을 걸러냄). `verify: none`인 필드(예: 분류형 `apr_stage`)는 검사하지 않고 수작업 샘플 점검 대상으로 둔다.
  * **검증의 한계(보고서에 명시):** 문자열 검사는 "인용문이 원문에 존재함"만 보증하며, 추출한 `text`가 그 인용문에서 실제로 도출되는지(함의)는 보증하지 않는다.

### 4.3.1 `extraction_fields` (도메인 범용화)
도메인 특화 추출 필드는 코드에 두지 않고 `interests.yaml`에서 읽는다. `extract`는 시작 시 이 정의로 **JSON 스키마와 프롬프트를 동적으로 구성**한다.

```yaml
# interests.example.yaml (APR 프로필 예시)
profile:
  name: "Runtime APR"
  description: "프로그램 실행 중 버그를 수정하는 자동 프로그램 수정 연구"
topics:
  - name: "Core APR"
    weight: 1.0
    keywords: ["automated program repair", "patch generation"]
extraction_fields:
  - name: apr_stage
    type: multi_select            # multi_select | single_select | free_list
    description: "논문이 다루는 APR 단계"
    values: [Fault_Localization, Patch_Generation, Patch_Validation, Runtime_Patching, End_to_End]
    verify: none                  # none | mention
    coverage_axis: true           # gap의 커버리지 빈칸 분석 축으로 사용
  - name: approach
    type: multi_select
    values: [LLM-based, Agentic, Search-based, Template-based, Constraint-based, Hybrid]
    verify: none
    coverage_axis: true
  - name: target_lang
    type: multi_select
    values: [Java, Python, C/C++, Multi-lingual]
    aliases: { "C/C++": ["C", "C++", "C/C++"] }
    verify: mention               # 값(또는 별칭)이 원문에 등장해야 통과
    coverage_axis: true
  - name: benchmarks
    type: free_list               # 값 목록을 고정하지 않음 (원문에서 추출)
    verify: mention
    coverage_axis: true
```
* **코어 불변 요소:** `limitations`(+`evidence`), 서지 필드, `source`, 검증 로직은 도메인과 무관하므로 코드에 둔다. 도메인 필드는 전부 `fields` 아래에서 설정 기반으로 처리한다.
* **필드 정의 사용처가 모두 설정 기반이어야 한다:** (1) 추출 스키마/프롬프트, (2) 값 검증(`verify`), (3) `gap`의 커버리지 행렬(`coverage_axis: true`인 필드만), (4) Obsidian 노트 frontmatter 및 Dataview 표의 열, (5) `eval`의 필드별 정확도 집계. 코드에 필드 이름이 하드코딩되어 있으면 범용화가 깨진 것이다.
* **이식성 점검(선택):** APR이 아닌 도메인의 최소 프로필(필드 2~3개)로 `extract`가 코드 변경 없이 동작하는지 스모크 테스트한다. 보고서에서는 "다른 연구 분야로의 확장은 설정 파일만으로 가능하다"는 근거로 쓴다.

### 4.4 `recommend` & `decide` (단순화된 On-Demand 추천 큐)
* **기본 실행 방식:** 스케줄러/데몬 없이 사용자가 원할 때 실행하는 **On-demand CLI** (`gap-radar recommend`).
* **WIP = 1 규칙:** `state.json`에 `status: "pending"`인 추천이 존재하면 외부 API와 LLM을 호출하지 않고 *"결정 대기 중인 추천이 있습니다"*를 출력하고 즉시 종료한다.
* **쿨다운 설정:** `config.yaml`의 `cooldown_days` 값(기본 `3`, 데모/테스트 시 `0` 또는 `--now` 플래그로 우회 가능)을 따른다.
* **결정 처리 (`decide`):**
  * 방법 A (CLI): `gap-radar decide <id> add|skip|later --reason off-topic`
  * 방법 B (Obsidian UI): 생성된 추천 노트(`00_Inbox/Rec_YYYY-MM-DD.md`)의 YAML frontmatter에서 `decision: pending`을 `add` / `skip` / `later`로 수정하면, 다음 `gap-radar sync-decisions` 실행 시 코어가 이를 읽어 `state.json`을 갱신한다.
* **`later` 정의:** 이번 추천은 보류하되 완전한 거절은 아니다. 후보 풀에 남기고 `later_days`(config, 기본 14일) 동안 재추천하지 않으며, few-shot에서는 약한 부정 신호로만 쓴다. `skip`은 사유와 함께 강한 부정 신호로 쓴다.
* **오프라인 모드 (`--pool <file>`):** arXiv를 조회하는 대신 후보 풀 파일(JSONL)의 논문만으로 관련도를 계산해 순위를 낸다. Track 1 평가와 `--replay`에서 사용한다. 이 모드에서는 결정 상태를 `state.json`이 아닌 평가용 임시 상태로 격리한다.
* **Few-shot 취향 피드백:** 과거 `add`/`skip` 결정 로그(+사유)를 추천 프롬프트에 주입한다. *(과제 기간 내 라이브 로그가 적으므로 보고서에서는 "설계 및 구현 완료, 장기 효과 검증은 Future Work"로 정직하게 서술한다.)*

### 4.5 `llm_client.py` (LLM 래퍼 & `--replay` 재현 모드)
* **메인 엔진:** Gemini API를 기본으로 하되, 모델명과 프로바이더는 `config.yaml`에서만 지정한다. 모델 이름과 무료 티어 한도는 바뀔 수 있으므로 **구현 시점에 확인**하고 코드에 하드코딩하지 않는다.
* **응답 캐싱 & `--replay` 모드:**
  * 캐시 키는 **프롬프트 해시(SHA-256) + 모델명 + 온도 + 프롬프트 버전**이다. 프롬프트에는 순서가 불안정한 요소(집합 순서, 타임스탬프, 절대경로)를 넣지 않고, 코퍼스는 정렬해서 직렬화해 같은 입력이 항상 같은 키를 만들게 한다.
  * `gap-radar --replay ...` 옵션으로 실행하면 외부 API 호출 없이 `data/sample/sample_cache.json`에서 응답(LLM 응답과 arXiv 조회 결과)을 재생한다. 평가자가 **API 키를 발급받지 않고도 전체 파이프라인을 그대로 실행·검증**할 수 있고, 영상 녹화에서도 빠르게 시연할 수 있다.
  * **캐시에 없는 요청은 조용히 API를 호출하지 않고 명시적 오류로 종료**한다 (재현 실패를 숨기지 않기 위함).
  * 보고서에는 replay가 **파이프라인 동작의 재현**이며 LLM 출력의 재현성(같은 입력에 같은 답)을 뜻하지 않는다고 명시한다.
* **프라이버시 정책:**
  * 공개 저장소 및 무료 티어 API 데모에서는 **미공개 결과와 세부 기법을 제외한 일반화 버전의 `my_context.md`**만 전송한다.
  * 실제 미공개 연구 적용 시에는 학습 미사용이 보장되는 API 티어/모델로 전환해 사용한다.

### 4.6 `obsidian_adapter.py` (노트 안전 갱신)
* 도구가 쓰는 영역은 마커로 구분한다.
```markdown
<!-- gap-radar:start -->
(도구가 생성/갱신하는 내용: 요약, 구조화 필드, 근거 인용)
<!-- gap-radar:end -->

## My Thoughts
(사용자가 직접 쓰는 영역 - 도구는 절대 수정하지 않음)
```
* 이미 존재하는 노트를 다시 생성할 때는 **마커 안쪽만 교체**하고 바깥은 그대로 둔다. 마커가 없는 기존 노트는 덮어쓰지 않고 새 파일로 쓰거나 경고만 출력한다.
* 추천 노트의 `decision` frontmatter는 `sync-decisions`가 읽기만 하며, 처리 후에는 `decision_processed: true`만 추가한다.

### 4.7 `gap` 입력 규칙
* 재료는 두 가지다. (1) **전문 기반 레코드의 `limitations`** 클러스터링, (2) 초록만으로도 가능한 **`coverage_axis: true` 필드 조합의 커버리지 빈칸**(APR 프로필 예: `apr_stage × approach × benchmarks × target_lang`, 아직 아무도 조합하지 않은 영역).
* `abstract-only`/`abstract_missing` 레코드는 limitation 클러스터링에서 제외하고 커버리지 분석에만 쓰며, 리포트에 각 가설의 근거가 `full-text`인지 `abstract-only`인지 표시한다.
* 모든 가설에는 근거 논문 ID와 인용문(검증 통과분만)을 단다.

---

## 5. 평가 계획 (R6 / 보고서 Q3 — 2트랙 사례 연구)

보고서 분량(3~5쪽)과 Critical Evaluation 배점(10%)에 맞춰, 별도의 대규모 수작업 라벨링 대신 **2개의 집중된 사례 연구 트랙**으로 평가한다.

### Track 1: 회고적 통합 평가 (KCSE 논문 참고문헌 + Hard Negative, 총 30~40편)
* **데이터셋 구성 (각 레코드에 `dataset` 태그 부여):**
  * **Positive (15~20편, `kcse_positive`):** 기존에 작성한 KCSE APR 논문의 참고문헌 중 유효한 학술 논문(웹 문서/도구 등 비논문 항목은 제외하고 제외 기준 기록). PDF는 수작업 확보, 확보 비율을 기록.
  * **Hard Negative Distractors (10~15편, `hard_negative`):** 단순 무작위 논문이 아니라, **비-런타임 APR 논문, 일반 LLM 코드 생성/테스트 생성 논문** 등 헷갈릴 만한 arXiv `cs.SE` 논문을 의도적으로 혼합. 선정 기준을 미리 적어 둔다 (인용되지 않았다는 사실만으로 무관하다고 볼 수 없으므로 내 판단 기준을 명시).
* **분할 프로토콜 (순환 방지):** Positive 전체를 코퍼스이자 평가 대상으로 쓰지 않는다. 
  * 추천/필터링 평가: Positive 중 일부(k편)를 **후보 풀로 빼 두고**(leave-k-out), 나머지 Positive로 코퍼스를 구성한 뒤, 빼 둔 k편 + Hard Negative를 `--pool` 오프라인 모드에 넣어 순위를 본다.
  * Gap/Novelty 평가: Positive 코퍼스(전문 기반 우선)에 대해 실행한다. Hard Negative는 gap 입력에 넣지 않는다.
* **사전 확정(Pre-registration):** 실험을 돌리기 **전에** KCSE 논문이 주장한 gap 목록과 Related Work의 핵심 비교 논문 목록을 파일로 먼저 적어 두고, 이후 출력을 일치/부분 일치/불일치로 판정한다 (본인 논문이라 사후에 관대하게 채점하기 쉬우므로).
* **측정 항목 (소규모 사례 연구이므로 % 대신 `12/15` 형태의 건수 병기):**
  1. **추천/필터링 정확도:** 위 분할 프로토콜로 빼 둔 Positive가 Hard Negative보다 상위에 오르는지 (Top-k 적중 건수, k는 실험 전에 정해 둠, 예: 빼 둔 편수와 같게).
  2. **구조화 추출 정확도:** 샘플 **10편**을 수작업 정답과 대조(`extraction_fields`에 정의된 필드별, APR 프로필 예: `apr_stage`, `approach`, `benchmarks`, `target_lang`).
  3. **근거 검증률 (`verified rate`):** 전체 추출 레코드에 대해 코드로 자동 집계. `abstract-only`와 `full-text`를 구분해 보고하고, PDF 파싱 깨짐/환각 실패 사례를 유형별로 분류. 문자열 검증은 인용문 존재만 보증한다는 한계를 함께 기록.
  4. **Gap & Novelty 재발견 + 챗봇 baseline:** KCSE 논문의 문제 정의 수준 설명만 입력(정답 누출 방지)했을 때, 사전 확정한 논문의 Motivation Gap 목록과 Related Work 핵심 비교 논문을 얼마나 재발견하는지 판정한다. **같은 설명과 참고문헌 제목 목록을 일반 챗봇에도 입력해 같은 기준으로 판정**하여, 정답이 있는 조건에서 정량 비교한다. *(LLM 사전 지식 편향 가능성을 한계로 명시)*

### Track 2: 전진적 실사용 평가 & Baseline 비교 (현재 연구: Runtime APR)
* 현재 연구 중인 Runtime APR 코퍼스로 `gap` 및 `novelty`를 실행한다.
* **Baseline 비교:** 완전히 동일한 논문 목록과 `my_context.md`를 **일반 챗봇(ChatGPT / Claude 웹)**에 직접 붙여넣은 결과와 비교한다.
  * 비교 축: 근거 인용의 정확성(검증 가능한 주장 수, 존재하지 않는 논문/인용 수), 출력 일관성 및 비교표 누적 가능성, 내 연구 맥락 반영도(1~5점), 단발성 질문 대비 편의성 *(챗봇이 더 나은 점도 정직하게 기록)*.
  * **Blind 채점:** 두 출력을 섞어 어느 쪽이 도구 결과인지 모르는 상태에서 점수를 매긴 뒤 공개한다. 정답이 없는 트랙이라 주관적 평가임을 한계로 명시한다.

---

## 6. 시연 영상 시나리오 (3~5분)

코어 CLI 실행과 Obsidian · Zotero · Google Drive 실사용 화면을 자연스럽게 연결하여 보여준다. 긴 실행은 `--replay`로 사전 실행 결과를 재생해 시간을 줄이고, 실제 API 호출 화면은 `extract`와 `gap` 위주로 확보한다.

| 구간 | 시간 | 시연 내용 |
| :--- | :--- | :--- |
| **1. 문제 소개** | 0:00~0:30 | Runtime APR 연구 중 겪는 논문 탐색·비교·Gap 파악의 어려움 소개 |
| **2. 수집 & 추출** | 0:30~1:30 | Zotero에서 내보낸 `.bib`를 `import-bib`로 임포트(초록 보강 확인) → Google Drive `papers_inbox/`에 넣은 PDF 1~2편 `ingest` + `extract` 실행 → 초록 기반 vs 전문 기반 `limitations` 및 `verified: true` 근거 검증 확인 |
| **3. Obsidian 연동 & 추천** | 1:30~2:30 | Obsidian에서 자동 생성된 논문 노트와 **Dataview Literature Matrix** 확인 → `recommend --now` 실행 → 생성된 추천 노트에서 `decision: add` 수정 후 반영 + `pending` 상태에서 재실행 시 WIP=1 정지 동작 확인 |
| **4. Gap & Novelty** | 2:30~3:40 | `gap` 실행(근거 논문 ID가 달린 Gap 가설 리포트 확인) → `novelty` 실행(일반화된 Runtime APR 아이디어와 기존 코퍼스 비교 결과 확인) |
| **5. 평가 & 마무리** | 3:40~4:40 | KCSE 회고 실험 결과(건수 기반), 일반 챗봇과의 비교 요약, 확인된 한계점(초록 한계, PDF 파싱 등) 및 향후 개인 로드맵 소개 |

---

## 7. 보고서 매핑 (영어, 3~5쪽) 및 제출 체크리스트

### 보고서 구성 매핑
* **Q1. Motivation and Research Need:** §2.1 (APR 연구의 4가지 병목과 장기 사용 목적)
* **Q2. System Design and LLM Integration:** §1, §2.2~2.3, §3, §4 (파이프라인, LLM 제거 테스트, 챗봇 대비 가치, 환각 검증 및 `--replay` 설계)
* **Q3. Demonstration and Usefulness:** §5, §6 (대표 입출력 예시, Track 1 KCSE+Hard Negative 건수 결과, Track 2 챗봇 Baseline 비교)
* **Q4. Limitations and Future Use:** 확인된 한계(초록 기반 누락과 전문 확보 비율, PDF 파싱 오류, 문자열 검증은 인용 존재만 보증, `--replay`는 파이프라인 재현일 뿐 LLM 출력의 재현이 아님, 라이브 로그 부족으로 인한 few-shot 미검증, 모델 편향), Layer 2 개인 로드맵, 수업 이후 계속 사용할지 여부와 이유

### 최종 제출 체크리스트
- [ ] Technical Report PDF (영어, 3~5쪽, GitHub Public Repo URL 포함)
- [ ] Demo Video MP4 (3~5분, 실제 실행 화면, 한국어/영어)
- [ ] ZIP 파일명 규칙 준수 (`Assignment2_학번_이름.zip`)
- [ ] GitHub Public Repo + `README.md` (설치, 사용법, `--replay` 무키 재현 가이드)
- [ ] `data/sample/`에 샘플 코퍼스, 일반화된 `my_context.md`, `--replay` 캐시 커밋 (**오픈액세스 논문 기반만**, KCSE 참고문헌 중 비공개 논문의 전문과 파생 결과는 제외)
- [ ] `.gitignore` 검증 (저작권 PDF, 비공개 연구 결과, API 키, 개인 노트 미포함)
- [ ] Academic Integrity 명시 (사용한 LLM 모델, API, 오픈소스 라이브러리 표기)

---

## 8. 실행 순서 (Build Order)

1. **Step 1 (데이터 점검):** KCSE 참고문헌을 Zotero 7으로 임포트 후 Better BibTeX `.bib` 추출 → 유효 논문 수 및 초록 비율 확인. **PDF를 수작업으로 확보**해 `<citekey>.pdf`로 저장하고 확보 비율을 기록. 초록 샘플 몇 편에서 limitation 언급 비율을 세어 전문 기반의 필요성을 확인. Hard Negative arXiv 논문 10~15편을 선정 기준과 함께 선별. **평가 전에** KCSE 논문의 gap 목록과 핵심 비교 논문 목록을 파일로 사전 확정.
2. **Step 2 (코어 CLI 구현):** 레포지토리 초기화 → `llm_client.py`(Gemini + 캐시 + `--replay`, 캐시 키 결정성 테스트) → `import_bib.py` → `ingest.py` → `extract.py` → `analyze.py`(gap/novelty) → `recommend.py`(`--pool` 오프라인 모드 먼저, arXiv 조회는 이후).
3. **Step 3 (워크플로우 연결):** `obsidian_adapter.py`(노트/리포트 생성, Dataview 템플릿, frontmatter 결정 파싱) 구현 및 로컬 Google Drive `papers_inbox/` 경로 연결 테스트.
4. **Step 4 (평가 & Baseline):** Track 1(KCSE + Hard Negative, leave-k-out, 챗봇 baseline) 및 Track 2(Runtime APR + blind 챗봇 비교) 실행 및 결과 정리.
5. **Step 5 (산출물 완성):** `data/sample/` 및 `--replay` 캐시 생성 → 데모 영상 녹화 → 영어 기술 보고서(3~5쪽) 작성 → 최종 점검.

---

## 9. 우선순위와 축소 순서 (마감 압박 시)

* **반드시 지킬 것:** `import-bib`(초록 보강 포함), `ingest`+`extract`(근거 검증), `gap`, `novelty`, `eval`, `--replay`
* **다음 순위:** `recommend`/`decide`의 WIP=1 동작, Obsidian 노트 출력(관리 구역 마커 포함)
* **먼저 줄일 수 있는 것:** Dataview 매트릭스 고도화, `ingest`의 섹션 분리 정교화(폴백으로 대체), few-shot 피드백 구현 (설계만 서술)