from langchain_milvus import Milvus
from langchain_classic.chains import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from .config import Config

class RetrieverFactory:
    """Factory for creating retriever instances."""

    @staticmethod
    def create_retriever(embeddings):
        """Creates and returns a Milvus retriever."""
        Config.validate()
        
        vector_store = Milvus(
            embedding_function=embeddings,
            connection_args={
                "uri": Config.MILVUS_URI,
                "token": Config.MILVUS_TOKEN,
            },
            collection_name=Config.COLLECTION_NAME,
        )
        return vector_store.as_retriever(search_kwargs={"k": Config.RETRIEVAL_K})

    @staticmethod
    def create_history_aware_retriever(llm, retriever):
        """Creates a history-aware retriever chain."""
        
        contextualize_q_system_prompt = (
            "당신은 질문 재구성 전문가입니다. 대화 내역(chat_history)을 참고하여, "
            "후속 질문(follow_up_input)을 독립적인 질문(standalone question)으로 재구성합니다. "
            "후속 질문이 대화 내역과 관련 없다면, 그대로 사용하세요."
        )
        
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        
        return create_history_aware_retriever(llm, retriever, contextualize_q_prompt)
