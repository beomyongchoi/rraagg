import json
import os
from dotenv import load_dotenv
from langchain_milvus import Milvus
from langchain_naver import ClovaXEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
    """JSON 파일을 로드하고 문서를 청크로 분할하는 클래스"""
    def __init__(self, filepath):
        self.filepath = filepath
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            length_function=len,
        )

    def load_and_split(self):
        print(f"'{self.filepath}'에서 문서를 로드하고 분할합니다...")
        if not os.path.exists(self.filepath):
            print(f"오류: 데이터 파일 '{self.filepath}'을 찾을 수 없습니다.")
            return []

        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            print(f"오류: '{self.filepath}'에서 JSON을 읽거나 디코딩할 수 없습니다.")
            return []

        documents = []
        for case in raw_data:
            page_content = f"제목: {case.get('title', '')}\n문제점: {case.get('problem', '')}\n조치사항: {case.get('action', '')}"
            metadata = {
                "doc_code": case.get('doc_code', 'N/A'),
                "title": case.get('title', 'N/A'),
                "category": case.get('category', 'N/A'),
                "original_contents": case.get('contents', '')
            }
            
            splits = self.text_splitter.split_text(page_content)
            for split_content in splits:
                documents.append(Document(page_content=split_content, metadata=metadata))
        
        print(f"문서 로딩 및 분할 완료. 총 {len(documents)}개의 청크 생성됨.")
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