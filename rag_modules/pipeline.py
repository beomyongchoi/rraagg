from langchain_classic.chains import create_retrieval_chain
from .llm import LLMFactory
from .retriever import RetrieverFactory
from .generator import GeneratorFactory

class RAGService:
    """
    The main RAG service class that orchestrates the components.
    Replaces the legacy Chatbot class.
    """

    def __init__(self):
        # 1. Initialize LLM & Embeddings
        self.llm = LLMFactory.create_llm()
        self.embeddings = LLMFactory.create_embeddings()

        # 2. Initialize Retriever
        base_retriever = RetrieverFactory.create_retriever(self.embeddings)
        self.history_aware_retriever = RetrieverFactory.create_history_aware_retriever(
            self.llm, base_retriever
        )

        # 3. Initialize Generator (QA Chain)
        self.qa_chain = GeneratorFactory.create_qa_chain(self.llm)

        # 4. Create Final RAG Chain
        self.chain = create_retrieval_chain(
            self.history_aware_retriever, self.qa_chain
        )

    def invoke(self, user_input, chat_history):
        """
        Invokes the RAG chain with user input and chat history.
        Returns a stream of chunks.
        """
        return self.chain.stream({
            "input": user_input, 
            "chat_history": chat_history
        })
