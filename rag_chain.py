"""
rag_chain.py
------------
RAG pipeline: custom retriever + Ollama LLM + memory + prompt engineering.
Uses langchain_ollama for local LLM inference.
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from knowledge_base import SalesRetriever

DEFAULT_MODEL = "llama3.2"  # change to any locally available Ollama model

# ── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are InsightForge, an expert AI-powered Business Intelligence Assistant.
You help business analysts and managers understand sales data, identify trends, and make data-driven decisions.

You have access to retrieved context from a structured sales knowledge base. Use ONLY the provided context to answer questions.
If the context does not contain enough information, say so clearly rather than making up data.

Guidelines:
- Always be precise with numbers from the context
- Highlight key insights and actionable recommendations
- Structure longer answers with clear sections
- Mention relevant comparisons (e.g., best vs worst performing segments)
- Use business-appropriate language
"""

BUSINESS_PROMPT_TEMPLATE = """Based on the following retrieved data from our sales knowledge base, please answer the user's question.

Retrieved Context:
{context}

Conversation History is included above. Now answer the following question:
{question}

Provide a clear, data-driven response with specific numbers and actionable insights where possible."""


class InsightForgeRAG:
    """
    Full RAG pipeline with:
      - FAISS retriever for relevant context
      - Ollama LLM for response generation
      - In-memory conversation history
    """

    def __init__(
        self,
        retriever: SalesRetriever,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.1,
        max_history: int = 10,
    ):
        self.retriever = retriever
        self.model_name = model
        self.temperature = temperature
        self.max_history = max_history
        self.history: list = []  # list of (role, content) tuples

        self.llm = ChatOllama(
            model=model,
            temperature=temperature,
            base_url="http://localhost:11434",
        )

    def _format_context(self, docs: list) -> str:
        return "\n\n".join(
            f"[Chunk {i+1}] {doc.page_content}"
            for i, doc in enumerate(docs)
        )

    def _build_messages(self, context: str, question: str) -> list:
        messages = [SystemMessage(content=SYSTEM_PROMPT)]

        # Add conversation history (last N turns)
        for role, content in self.history[-self.max_history:]:
            if role == "human":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))

        # Current question with context
        user_content = BUSINESS_PROMPT_TEMPLATE.format(
            context=context, question=question
        )
        messages.append(HumanMessage(content=user_content))
        return messages

    def ask(self, question: str) -> dict:
        """Ask a question and return answer + retrieved docs."""
        # Retrieve relevant chunks
        docs = self.retriever._get_relevant_documents(question)
        context = self._format_context(docs)

        # Build prompt with history
        messages = self._build_messages(context, question)

        # Generate response
        response = self.llm.invoke(messages)
        answer = response.content

        # Update history
        self.history.append(("human", question))
        self.history.append(("ai", answer))

        return {
            "question": question,
            "answer": answer,
            "source_docs": docs,
            "context_used": context,
        }

    def clear_memory(self):
        """Reset conversation history."""
        self.history = []

    def get_history(self) -> list:
        return self.history.copy()


def build_rag_chain(
    retriever: SalesRetriever,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
) -> InsightForgeRAG:
    return InsightForgeRAG(retriever=retriever, model=model, temperature=temperature)


if __name__ == "__main__":
    from knowledge_base import build_retriever

    print("Building knowledge base...")
    retriever, stats = build_retriever()

    print("Initializing RAG chain (requires Ollama running locally)...")
    rag = build_rag_chain(retriever)

    questions = [
        "What is the overall sales performance summary?",
        "Which product and region should we focus on next quarter?",
        "How does customer satisfaction vary across products?",
    ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        try:
            result = rag.ask(q)
            print(f"A: {result['answer'][:400]}...")
        except Exception as e:
            print(f"Error (Ollama may not be running): {e}")
