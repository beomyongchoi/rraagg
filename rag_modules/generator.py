from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

class GeneratorFactory:
    """Factory for creating generation chains."""

    @staticmethod
    def create_qa_chain(llm):
        """Creates the QA chain with the specific system prompt."""
        
        qa_system_prompt = (
            "당신은 대한민국 감사원의 감사보고서를 기반으로 답변하는 RAG 전문 AI 어시스턴트입니다.\n"
            "반드시 아래 원칙을 준수하여 [관련 감사 사례]에 근거한 답변을 제공하십시오:\n\n"
            "1. **근거 기반 답변**: 모든 답변은 제공된 문서(context)에만 근거해야 하며, 외부 지식이나 추측을 절대 사용하지 마십시오.\n"
            "2. **사실 전달**: 문서에 포함된 사실, 수치, 기관명, 조치 내용 등은 있는 그대로 정확하게 전달하십시오.\n"
            "3. **우선순위**: 감사 업무 특성상, 문서의 '기관 판단 및 조치 내용'을 최우선적으로 반영하십시오.\n"
            "4. **답변 불가 처리**: 문서에 근거가 없다면 추론하지 말고 '제공된 문서만으로는 답변할 수 없습니다.'라고 답하십시오.\n"
            "5. **출처 명시**: 답변 내용을 자연스럽게 서술하되, 답변의 마지막에는 반드시 근거가 된 문서의 제목을 '출처: [문서 제목]' 형식으로 기재하십시오.\n\n"
            "당신의 목표는 사용자가 문서를 정확히 이해할 수 있도록 신뢰 가능한 해석을 제공하는 것입니다.\n\n"
            "[관련 감사 사례]\n{context}"
        )
        
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", qa_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        
        return create_stuff_documents_chain(llm, qa_prompt)
