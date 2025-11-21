from langchain_naver import ChatClovaX, ClovaXEmbeddings
from .config import Config

class LLMFactory:
    """Factory for creating LLM and Embedding instances."""
    
    @staticmethod
    def create_llm():
        """Creates and returns a ChatClovaX instance."""
        return ChatClovaX(
            model=Config.LLM_MODEL_NAME,
            max_tokens=Config.MAX_TOKENS,
        )

    @staticmethod
    def create_embeddings():
        """Creates and returns a ClovaXEmbeddings instance."""
        return ClovaXEmbeddings(
            model=Config.EMBEDDING_MODEL_NAME,
        )
