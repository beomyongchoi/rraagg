import os
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Dict

# 챗봇 로직을 담고 있는 모듈을 가져옵니다.
from rag_modules.pipeline import RAGService

# --- FastAPI 애플리케이션 설정 ---
app = FastAPI()

# 정적 파일(HTML, CSS, JS)을 제공하기 위한 경로 설정
# 'static' 디렉토리에 있는 파일들을 / 경로를 통해 접근할 수 있게 합니다.
static_path = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_path), name="static")

# --- 챗봇 로딩 ---
# 서버 시작 시 챗봇 인스턴스를 생성합니다.
chatbot_instance = None
try:
    chatbot_instance = RAGService()
    print("RAG 서비스가 성공적으로 초기화되었습니다.")
except ValueError as e:
    print(f"[설정 오류] {e}")
    print("챗봇 기능이 비활성화되었습니다. .env 파일을 확인해주세요.")
except Exception as e:
    print(f"[오류] 챗봇 초기화 중 예상치 못한 오류가 발생했습니다: {e}")
    chatbot_instance = None

# --- API 엔드포인트 정의 ---

# Pydantic 모델: /chat 엔드포인트가 받을 요청 본문의 형식을 정의합니다.
class ChatRequest(BaseModel):
    input: str
    chat_history: List[Dict[str, str]]

@app.get("/", response_class=HTMLResponse)
async def get_root(request: Request):
    """루트 경로 접속 시 채팅 UI를 반환합니다."""
    with open(os.path.join(static_path, "index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """채팅 메시지를 받아 챗봇의 답변을 스트리밍으로 반환합니다."""
    if chatbot_instance is None:
        return {"error": "챗봇이 초기화되지 않았습니다. 서버 로그를 확인해주세요."}

    async def stream_generator():
        # 챗봇의 스트리밍 응답을 생성합니다.
        # 각 청크(chunk)는 'answer' 키를 포함할 수 있습니다.
        for chunk in chatbot_instance.invoke(request.input, request.chat_history):
            if "answer" in chunk:
                yield chunk["answer"]

    return StreamingResponse(stream_generator(), media_type="text/plain")

# --- 서버 실행 ---
# 이 파일을 직접 실행할 때 FastAPI 개발 서버(uvicorn)를 시작합니다.
if __name__ == "__main__":
    print("="*50)
    print("RAG 챗봇 서비스를 시작합니다.")
    print("웹 브라우저에서 http://127.0.0.1:8000 로 접속하세요.")
    if chatbot_instance is None:
         print("[중요] 챗봇이 비활성화 상태로 실행됩니다. .env 설정 및 Milvus 연결을 확인해주세요.")
    print("="*50)
    uvicorn.run(app, host="0.0.0.0", port=8000)
