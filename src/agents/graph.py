"""
RAG workflow
"""

from typing import Dict
import logging

from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

from .state import GraphState
from ..retrieval import HybridRetriever
from ..config import OLLAMA_MODEL, OLLAMA_BASE_URL, TEMPERATURE, MAX_RETRIES

logger = logging.getLogger(__name__)


def get_llm():
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=TEMPERATURE,
    )


def retrieve_documents(state: GraphState, retriever: HybridRetriever) -> Dict:
    docs = retriever.search(
        query=state["question"],
        top_k_vector=5,
        top_k_bm25=3,
        final_top_k=5,
    )
    return {
        "question": state["question"],
        "documents": docs,
        "retries": state.get("retries", 0),
    }


def generate_answer(state: GraphState) -> Dict:
    llm = get_llm()
    context = "\n\n".join(doc["text"] for doc in state["documents"])

    prompt = ChatPromptTemplate.from_template(
        """You are answering company policy questions.

Rules:
- Answer in complete sentences.
- Do not return partial facts.
- If yes/no, say Yes or No and explain briefly.
- Use ONLY the context.
- If insufficient info, say "I don't know".

Question:
{question}

Context:
{context}

Answer:
"""
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "question": state["question"],
            "context": context,
        }
    )

    return {
        **state,
        "generation": answer,
    }


def decide_to_finish(state: GraphState) -> str:
    if state.get("retries", 0) >= MAX_RETRIES:
        return "finish"
    return "finish"


def create_graph(retriever: HybridRetriever):
    graph = StateGraph(GraphState)

    graph.add_node("retrieve", lambda s: retrieve_documents(s, retriever))
    graph.add_node("generate", generate_answer)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()
