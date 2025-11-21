# 🛠️ RAG 서비스 기술 가이드 (Technical Guide)

이 문서는 **공공기관 감사보고서 기반 RAG(검색 증강 생성) 어시스턴트** 서비스의 기술적인 구조와 동작 원리를 설명합니다.  
이 서비스를 처음 접하는 개발자가 시스템을 이해하고 유지보수할 수 있도록 작성되었습니다.

---

## 1. 기술 스택 (Tech Stack)

이 서비스는 Python 기반의 최신 LLM 애플리케이션 프레임워크를 사용하여 구축되었습니다.

| 구분 | 기술 / 라이브러리 | 설명 |
| :--- | :--- | :--- |
| **Language** | **Python 3.x** | 핵심 개발 언어 |
| **Web Framework** | **FastAPI** | 고성능 비동기 웹 API 서버 (`main.py`) |
| **LLM Framework** | **LangChain** | LLM 애플리케이션 구축을 위한 오케스트레이션 도구 |
| **LLM Model** | **Naver HyperClova X** | `HCX-DASH-002` 모델 사용 (한국어 특화) |
| **Embedding** | **bge-m3** | 텍스트 임베딩 모델 (`ClovaXEmbeddings` 통해 사용) |
| **Vector DB** | **Milvus** | 대규모 벡터 데이터 저장 및 검색 (Cloud/Local) |
| **Frontend** | **HTML/JS (Vanilla)** | `/static` 폴더 내 정적 파일로 제공되는 심플한 채팅 UI |

---

## 2. RAG 아키텍처 및 동작 흐름 (RAG Workflow)

사용자의 질문이 들어왔을 때 답변이 생성되는 과정은 다음과 같습니다. (`rag_modules/pipeline.py` 참조)

### Step 1: 질문 재구성 (Query Reformulation)
*   **목적**: 사용자의 질문이 이전 대화 맥락(Context)에 의존적인 경우, 이를 독립적인 질문으로 변환합니다.
*   **동작**: `History-Aware Retriever`가 대화 기록(`chat_history`)을 분석하여 모호한 질문(예: "그거에 대해 더 알려줘")을 구체적인 질문(예: "부실시공 감사 사례에 대해 더 알려줘")으로 재작성합니다.

### Step 2: 문서 검색 (Retrieval)
*   **동작**: 재구성된 질문을 `bge-m3` 모델로 임베딩(Vectorization)합니다.
*   **검색**: Milvus 벡터 저장소에서 질문과 가장 유사도가 높은 **상위 5개(`k=5`)** 문서 청크(Chunk)를 검색합니다.
*   **데이터**: 검색된 데이터는 감사 보고서의 텍스트 조각들입니다.

### Step 3: 답변 생성 (Generation)
*   **프롬프트**: 검색된 문서 조각들(`context`)과 사용자의 질문(`input`)을 시스템 프롬프트에 주입합니다.
*   **시스템 프롬프트 원칙**:
    1.  제공된 문서에만 근거하여 답변 (외부 지식 배제)
    2.  사실/수치/기관명 정확히 전달
    3.  답변 하단에 출처 명시
*   **LLM**: HyperClova X가 완성된 프롬프트를 바탕으로 최종 답변을 생성하여 스트리밍합니다.

---

## 3. 채팅 히스토리 관리 (Chat History Management)

이 서비스는 **Stateless(무상태)** 백엔드 구조를 가집니다. 즉, 서버는 대화 내용을 DB에 저장하지 않습니다.

*   **클라이언트 주도**: 채팅 히스토리는 **클라이언트(브라우저)** 가 관리합니다.
*   **전송 방식**: 사용자가 메시지를 보낼 때마다, 지금까지의 대화 내역 전체(`chat_history`)를 API 요청(`POST /chat`)의 본문에 포함하여 서버로 전송합니다.
*   **서버 처리**:
    1.  `main.py`에서 요청을 받으면 `chat_history` 리스트를 추출합니다.
    2.  이 리스트를 `RAGService.invoke()` 메서드에 전달합니다.
    3.  LangChain 내부에서 이 히스토리를 참고하여 **Step 1(질문 재구성)** 을 수행합니다.

---

## 4. 모듈화된 파일 구조 (Modular Structure)

리팩토링을 통해 각 기능이 독립적인 모듈로 분리되었습니다. (`rag_modules/` 디렉토리)

*   **`rag_modules/config.py`**: 환경 변수(API Key) 및 전역 설정(모델명, K값) 관리.
*   **`rag_modules/llm.py`**: LLM 및 Embedding 모델 인스턴스 생성 (Factory 패턴).
*   **`rag_modules/retriever.py`**: Milvus 연결 및 검색 로직, History-Aware 검색기 생성.
*   **`rag_modules/generator.py`**: 시스템 프롬프트 정의 및 답변 생성 체인(QA Chain) 구성.
*   **`rag_modules/pipeline.py`**: 위 모듈들을 조립하여 최종 `RAGService`를 제공하는 메인 클래스.
*   `main.py`: FastAPI 웹 서버. `RAGService`를 가져와 사용합니다.

---

## 5. 확장 가이드: 새로운 레고 블록 추가하기 (How to Extend)

이 시스템은 레고처럼 부품을 교체하거나 추가하기 쉽게 설계되었습니다.

### 시나리오 A: 프롬프트만 수정하고 싶을 때
1.  `rag_modules/generator.py` 파일을 엽니다.
2.  `qa_system_prompt` 변수의 내용을 수정합니다.
3.  서버를 재시작하면 즉시 반영됩니다.

### 시나리오 B: 검색기(Retriever)를 변경하고 싶을 때 (예: FAISS로 교체)
1.  `rag_modules/retriever.py`에 새로운 메서드(예: `create_faiss_retriever`)를 추가합니다.
2.  `rag_modules/pipeline.py`의 `__init__` 메서드에서 `RetrieverFactory.create_retriever` 대신 새로 만든 메서드를 호출하도록 변경합니다.

### 시나리오 C: 새로운 기능을 파이프라인에 추가하고 싶을 때 (예: 답변 후처리)
1.  새로운 모듈 파일(예: `rag_modules/postprocessor.py`)을 생성합니다.
2.  `rag_modules/pipeline.py`에서 해당 모듈을 import합니다.
3.  `self.chain`을 구성할 때, 기존 체인 뒤에 새로운 후처리 단계를 연결합니다. (LangChain의 `|` 연산자 활용 가능)

### 시나리오 D: RAGAS 평가 실행
1.  `evaluation/evaluate_ragas.py` 스크립트를 실행합니다.
2.  이 스크립트는 현재 파이프라인을 자동으로 불러와 테스트 질문을 던지고 성능을 평가합니다.
