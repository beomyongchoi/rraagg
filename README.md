# RAG 챗봇 서비스 (HyperCLOVA X 기반)

이 프로젝트는 LangChain, FastAPI를 사용하여 HyperCLOVA X 모델 기반의 대화형 RAG(Retrieval Augmented Generation) 챗봇 서비스를 구축합니다. 사용자의 질문에 대해 미리 준비된 감사 보고서(`audit_cases.json`) 내용을 검색하여 답변하며, 대화의 맥락을 기억합니다.

## 프로젝트 구조

```
/rag-service/
├── main.py           # FastAPI 웹 서버 실행 파일
├── requirements.txt  # 필요한 라이브러리 목록
├── README.md         # 현재 파일 (실행 방법 안내)
|
├── rag_components/   # RAG 파이프라인 모듈
│   ├── __init__.py
│   ├── chatbot.py    # 대화형 RAG 체인 로직 (HyperCLOVA X 연동)
│   └── setup.py      # 문서 로딩 및 벡터 DB 생성 (HyperCLOVA X 연동)
│
└── static/             # 프론트엔드 파일
    └── index.html      # 간단한 채팅 UI
```

## 시작하기

아래 단계를 따라 RAG 챗봇 서비스를 설정하고 실행할 수 있습니다.

### 1. `.env` 파일 설정

HyperCLOVA X API 키를 `.env` 파일에 설정해야 합니다. `rag-service/` 디렉토리 안에 `.env` 파일을 생성하고 다음 내용을 추가합니다.

```dotenv
NCLOUD_API_KEY=YOUR_NAVER_CLOUD_API_KEY
NCLOUD_API_GW_API_KEY=YOUR_NAVER_CLOUD_API_GATEWAY_API_KEY
NCLOUD_API_GW_SECRET_KEY=YOUR_NAVER_CLOUD_API_GATEWAY_SECRET_KEY
```

-   `YOUR_NAVER_CLOUD_API_KEY`: 네이버 클라우드 플랫폼에서 발급받은 API Key를 입력하세요.
-   `YOUR_NAVER_CLOUD_API_GATEWAY_API_KEY`: API Gateway에서 발급받은 API Key를 입력하세요.
-   `YOUR_NAVER_CLOUD_API_GATEWAY_SECRET_KEY`: API Gateway에서 발급받은 Secret Key를 입력하세요.

### 2. 데이터 파일 준비

`audit_cases.json` 파일이 `rag-service/` 디렉토리의 상위 디렉토리(`rag/`)에 위치하는지 확인하세요. 코드에서는 `../audit_cases.json` 경로를 사용합니다.

### 3. 라이브러리 설치

`rag-service/` 디렉토리로 이동하여 필요한 Python 라이브러리들을 설치합니다.

```bash
cd rag-service
pip3 install -r requirements.txt
```

### 4. 벡터 데이터베이스 생성

문서 데이터를 벡터화하고 검색 인덱스(FAISS)를 생성해야 합니다. 이 작업은 **최초 1회만** 실행하면 됩니다.

```bash
# rag-service 디렉토리 안에서 실행
python3 rag_components/setup.py
```

이 스크립트가 성공적으로 완료되면 `rag-service/` 폴더 안에 `faiss_index_clova`라는 디렉토리가 생성됩니다. 이 과정은 API 사용량과 데이터 크기에 따라 시간이 소요될 수 있습니다.

### 5. 서비스 실행

이제 FastAPI 웹 서버를 시작합니다.

```bash
# rag-service 디렉토리 안에서 실행
python3 main.py
```

### 6. 챗봇 사용

서버가 실행되면, 웹 브라우저를 열고 주소창에 아래 주소를 입력하여 접속합니다.

**http://127.0.0.1:8000**

이제 HyperCLOVA X 기반의 대화형 챗봇을 사용하실 수 있습니다!
