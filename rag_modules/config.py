import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Configuration settings for the RAG service."""
    
    # Milvus Settings
    MILVUS_URI = os.getenv("MILVUS_URI")
    MILVUS_TOKEN = os.getenv("MILVUS_TOKEN")
    COLLECTION_NAME = "audit_cases_clova"
    
    # LLM Settings
    LLM_MODEL_NAME = "HCX-DASH-002"
    EMBEDDING_MODEL_NAME = "bge-m3"
    MAX_TOKENS = 1024
    
    # Retrieval Settings
    RETRIEVAL_K = 5

    @classmethod
    def validate(cls):
        """Validate that essential environment variables are set."""
        if not cls.MILVUS_URI or not cls.MILVUS_TOKEN:
            raise ValueError(
                "MILVUS_URI or MILVUS_TOKEN environment variables are missing. "
                "Please check your .env file."
            )
