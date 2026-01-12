"""
Self-corrective RAG workflow using LangGraph.
"""

from typing import Dict, Any
import logging

from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableLambda

from .state import GraphState
from ..retrieval import HybridRetriever
from ..config import OLLAMA_MODEL, OLLAMA_BASE_URL, TEMPERATURE, MAX_RETRIES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


RETRIEVAL_GRADER_PROMPT = """
You are a document relevance grader.

Document:
{document}

Question:
{question}

Respond ONLY as JSON:
{"score": "yes"} or {"score": "no"}
"""

GENERATION_PROMPT = """
You are a company policy assistant.

Use ONLY the context below to answer the question accurately.
If the answer is not present in the context, say so clearly.

Context:
{context}

Question:
{question}

Answer:
"""

HALLUCINATION_GRADER_PROMPT = """
Check if the answer is fully supported by the documents.

Documents:
{documents}

Answer:
{generation}

Respond ONLY as JSON:
{"score": "yes"} or {"score": "no"}
"""

ANSWER_GRADER_PROMPT = """
Check if the answer fully addresses the question.

Question:
{question}

Answer:
{generation}

Respond ONLY as JSON:
{"score": "yes"} or {"score": "no"}
"""


def safe_get_grade(score: dict) -> str:
    """
    Normalize grader output safely.
    """
    grade = score.get("score", "no")
    if isinstance(grade, list):
        grade = grade[0] if grade else "no"
    return str(grade).strip().lower()


def get_llm():
    """
    LLM used for final answer generation.
    """
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=TEMPERATURE,
    )


def get_grader_llm():
    """
    LLM used for grading tasks only.
    """
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        format="json",
    )


def normalize_input(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize input from LangSmith Chat, CLI, or API.
    """
    question = None
    messages = state.get("messages", [])

    if messages:
        last = messages[-1]
        if hasattr(last, "content"):
            question = last.content
        elif isinstance(last, dict):
            question = last.get("content")
        elif isinstance(last, str):
            question = last

    if not question:
        question = state.get("question") or state.get("input")

    while isinstance(question, (list, tuple)):
        question = question[0] if question else None

    if not question or not str(question).strip():
        raise ValueError("No valid question found")

    return {
        "messages": messages,
        "question": str(question).strip(),
        "documents": [],
        "generation": "",
        "retries": 0,
    }


def retrieve_documents(state: GraphState, retriever: HybridRetriever) -> Dict:
    """
    Retrieve documents using hybrid search.
    """
    documents = retriever.search(
        query=state["question"],
        top_k_vector=8,
        top_k_bm25=5,
        final_top_k=8,
    )

    return {**state, "documents": documents}


def grade_documents(state: GraphState) -> Dict:
    """
    Filter documents using silent relevance grading.
    """

    def grade(inputs):
        llm = get_grader_llm()
        chain = (
            ChatPromptTemplate.from_template(RETRIEVAL_GRADER_PROMPT)
            | llm
            | JsonOutputParser()
        )
        return chain.invoke(inputs)

    grader = RunnableLambda(grade)
    filtered = []

    for doc in state["documents"]:
        try:
            score = grader.invoke(
                {"question": state["question"], "document": doc["text"]}
            )
            if safe_get_grade(score) == "yes":
                filtered.append(doc)
        except Exception:
            filtered.append(doc)

    return {**state, "documents": filtered}


def generate_answer(state: GraphState) -> Dict:
    """
    Generate final answer.
    This is the ONLY node that produces chat output.
    """
    llm = get_llm()
    context = "\n\n".join(d["text"] for d in state["documents"])

    chain = (
        ChatPromptTemplate.from_template(GENERATION_PROMPT) | llm | StrOutputParser()
    )

    answer = chain.invoke({"question": state["question"], "context": context})

    human_messages = [
        m for m in state.get("messages", []) if isinstance(m, HumanMessage)
    ]

    return {
        **state,
        "generation": answer,
        "messages": human_messages + [AIMessage(content=answer)],
    }


def check_hallucination(state: GraphState) -> Dict:
    """
    Check if answer is grounded in documents.
    """

    def grade(inputs):
        llm = get_grader_llm()
        chain = (
            ChatPromptTemplate.from_template(HALLUCINATION_GRADER_PROMPT)
            | llm
            | JsonOutputParser()
        )
        return chain.invoke(inputs)

    grader = RunnableLambda(grade)

    try:
        score = grader.invoke(
            {
                "documents": "\n\n".join(d["text"] for d in state["documents"]),
                "generation": state["generation"],
            }
        )
        grounded = safe_get_grade(score)
    except Exception:
        grounded = "yes"

    return {**state, "hallucination_check": grounded}


def grade_answer(state: GraphState) -> Dict:
    """
    Check if answer addresses the question.
    """

    def grade(inputs):
        llm = get_grader_llm()
        chain = (
            ChatPromptTemplate.from_template(ANSWER_GRADER_PROMPT)
            | llm
            | JsonOutputParser()
        )
        return chain.invoke(inputs)

    grader = RunnableLambda(grade)

    try:
        score = grader.invoke(
            {
                "question": state["question"],
                "generation": state["generation"],
            }
        )
        useful = safe_get_grade(score)
    except Exception:
        useful = "yes"

    return {**state, "answer_useful": useful}


def increment_retries(state: GraphState) -> Dict:
    """
    Increment retry counter.
    """
    return {**state, "retries": state.get("retries", 0) + 1}


def decide_to_finish(state: GraphState) -> str:
    """
    Decide whether to finish or regenerate.
    """
    if state.get("retries", 0) >= MAX_RETRIES:
        return "finish"

    if (
        state.get("hallucination_check") == "yes"
        and state.get("answer_useful") == "yes"
    ):
        return "finish"

    return "regenerate"


def create_graph(retriever: HybridRetriever):
    """
    Build and compile the LangGraph workflow.
    """
    workflow = StateGraph(GraphState)

    workflow.add_node("normalize", normalize_input)
    workflow.add_node("retrieve", lambda s: retrieve_documents(s, retriever))
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("check_hallucination", check_hallucination)
    workflow.add_node("grade_answer", grade_answer)
    workflow.add_node("increment_retries", increment_retries)

    workflow.add_edge(START, "normalize")
    workflow.add_edge("normalize", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_edge("grade_documents", "generate")
    workflow.add_edge("generate", "check_hallucination")
    workflow.add_edge("check_hallucination", "grade_answer")

    workflow.add_conditional_edges(
        "grade_answer",
        decide_to_finish,
        {"finish": END, "regenerate": "increment_retries"},
    )

    workflow.add_edge("increment_retries", "generate")

    return workflow.compile()
