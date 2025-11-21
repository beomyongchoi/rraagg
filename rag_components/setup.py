import json
import os
import sys
from typing import List, Dict
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_milvus import Milvus
from langchain_naver import ClovaXEmbeddings

# Add parent directory to path to import rag_modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_modules.llm import LLMFactory

# Try to import RecursiveCharacterTextSplitter
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:
        print("Error: 'langchain-text-splitters' is required. Please install it: pip install langchain-text-splitters")
        sys.exit(1)

# --- 설정값 ---
# .env 파일에서 환경 변수(API 키 등)를 로드합니다.
# 이 스크립트는 'rag-service' 디렉토리에서 실행되어야 합니다.
load_dotenv()

CONFIG = {
    "data_path": "../audit_cases.json",
    "embedding_model": "bge-m3", # 사용자 지정 모델
    "collection_name": "audit_cases_clova", # Milvus 컬렉션 이름
}

class DocumentLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.data = self._load_json()

    def _load_json(self) -> List[Dict]:
        with open(self.file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def load_and_split(self) -> List[Document]:
        documents = []
        # Chunking configuration
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", " ", ""]
        )

        print(f"Processing {len(self.data)} cases with context-aware chunking...")
        
        for case in self.data:
            # 1. Create a Context Header for every chunk
            # This ensures that even if a chunk is in the middle of the text, 
            # the LLM knows which case it belongs to.
            header = (
                f"제목: {case.get('title', '')}\n"
                f"분야: {case.get('category', '')}\n"
                f"날짜: {case.get('date', '')}\n"
                f"문제점: {case.get('problem', '')}\n"
                f"조치사항: {case.get('action', '')}\n"
                f"상세내용:\n"
            )
            
            contents = case.get('contents', '')
            if not contents:
                continue

            # 2. Split the detailed contents
            chunks = text_splitter.split_text(contents)
            
            for chunk in chunks:
                # 3. Combine Header + Chunk
                page_content = header + chunk
                
                # 4. Metadata for filtering and reference
                metadata = {
                    "doc_code": case.get('doc_code', 'N/A'),
                    "title": case.get('title', 'N/A'),
                    "category": case.get('category', 'N/A'),
                    "date": case.get('date', 'N/A'),
                    # org_name is not explicitly in the JSON, using N/A or could be extracted from contents if needed
                    "org_name": "N/A", 
                }
                documents.append(Document(page_content=page_content, metadata=metadata))
                
        print(f"Generated {len(documents)} document chunks from {len(self.data)} cases.")
        return documents

class VectorStoreBuilder:
    """문서로부터 Milvus 벡터 저장소를 구축하는 클래스"""
    def __init__(self, config):
        self.config = config
        # 사용자가 지정한 ClovaXEmbeddings로 교체
        self.embeddings = ClovaXEmbeddings(
            model=config["embedding_model"]
        )

    def build_and_save(self, documents):
        if not documents:
            print("벡터 저장소를 만들 문서가 없습니다.")
            return
            
        print(f"{len(documents)}개의 문서를 '{self.config['embedding_model']}' 모델로 임베딩하여 Milvus에 업로드합니다...")
        
        milvus_uri = os.getenv("MILVUS_URI")
        milvus_token = os.getenv("MILVUS_TOKEN")
        
        if not milvus_uri or not milvus_token:
            print("[오류] .env 파일에 MILVUS_URI와 MILVUS_TOKEN이 설정되어 있지 않습니다.")
            return

        try:
            # Milvus 컬렉션 생성 및 데이터 삽입
            # drop_old=True로 설정하여 기존 데이터가 있다면 삭제하고 새로 생성
            vector_store = Milvus.from_documents(
                documents,
                self.embeddings,
                connection_args={
                    "uri": milvus_uri,
                    "token": milvus_token,
                },
                collection_name=self.config["collection_name"],
                drop_old=True
            )
            print(f"Milvus 컬렉션 '{self.config['collection_name']}'에 데이터가 성공적으로 업로드되었습니다.")
        except Exception as e:
            print(f"벡터 저장소 구축 중 오류 발생: {e}")
            print("Milvus 연결 정보와 Naver Cloud API 키를 확인해주세요.")

if __name__ == "__main__":
    # 1. 문서 로드 및 분할
    loader = DocumentLoader(CONFIG["data_path"])
    documents = loader.load_and_split()
    
    # 2. 벡터 저장소 구축 및 저장
    if documents:
        vs_builder = VectorStoreBuilder(CONFIG)
        vs_builder.build_and_save(documents)