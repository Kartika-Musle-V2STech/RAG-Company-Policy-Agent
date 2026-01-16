"""
Self-corrective RAG workflow using LangGraph.
"""

import logging
import re
from typing import Dict, Any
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
You are a helpful company policy assistant providing accurate information from company documents.

Use the context below to answer the question. The context may include regular text, lists, or tables.

Instructions:
- Answer clearly and concisely based only on the provided context
- If the context contains structured data (tables with pipes | and dashes -), extract all relevant information from it
- Present your answer in a natural, readable way
- If the answer is not in the context, state that clearly
- Be complete but concise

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
    Normalize and validate user input.
    Rejects empty or non-meaningful queries early.
    """

    messages = state.get("messages", [])
    question = None

    if messages:
        last = messages[-1]
        if isinstance(last, HumanMessage):
            question = last.content
        elif isinstance(last, dict):
            question = last.get("text") or last.get("content")
        elif isinstance(last, str):
            question = last

    if not question:
        question = state.get("question") or state.get("input")

    while isinstance(question, (list, tuple)):
        question = question[0] if question else None

    question_text = str(question).strip() if question else ""

    if (
        not question_text
        or len(question_text) < 3
        or not re.search(r"[a-zA-Z0-9]", question_text)
    ):
        return {
            "messages": [],
            "question": "",
            "documents": [],
            "generation": "Please add a valid query.",
            "retries": 0,
            "invalid_input": True,
        }

    messages = [HumanMessage(content=question_text)]

    return {
        "messages": messages,
        "question": question_text,
        "documents": [],
        "generation": "",
        "retries": 0,
        "invalid_input": False,
    }


def is_conversational(state: GraphState) -> str:
    """
    Determine if the question is conversational (greeting/small talk) or policy-related.
    Returns 'conversational' or 'policy_query'
    """
    question = state["question"].lower().strip()

    # Common greetings and conversational patterns
    greetings = [
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you",
        "what's up",
        "whats up",
        "sup",
        "greetings",
        "thank you",
        "thanks",
        "bye",
        "goodbye",
        "see you",
    ]

    # Check if it's a simple greeting
    if (
        any(greeting in question for greeting in greetings)
        and len(question.split()) <= 5
    ):
        return "conversational"

    return "policy_query"


def handle_conversation(state: GraphState) -> Dict:
    """
    Handle conversational queries (greetings, small talk) without document retrieval.
    """
    question = state["question"].lower().strip()

    # Simple conversational responses
    if any(
        word in question
        for word in [
            "hi",
            "hello",
            "hey",
            "good morning",
            "good afternoon",
            "good evening",
        ]
    ):
        response = "Hello! I'm your company policy assistant. I can help you with questions about company policies, procedures, and guidelines. What would you like to know?"
    elif any(word in question for word in ["how are you", "what's up", "whats up"]):
        response = "I'm doing well, thank you! I'm here to help you with any questions about company policies. What can I assist you with?"
    elif any(word in question for word in ["thank", "thanks"]):
        response = "You're welcome! Let me know if you have any other questions about company policies."
    elif any(word in question for word in ["bye", "goodbye", "see you"]):
        response = "Goodbye! Feel free to come back if you have any questions about company policies."
    else:
        response = "I'm here to help with company policy questions. What would you like to know?"

    human_messages = [
        m for m in state.get("messages", []) if isinstance(m, HumanMessage)
    ]

    return {
        **state,
        "generation": response,
        "messages": human_messages + [AIMessage(content=response)],
    }


def retrieve_documents(state: GraphState, retriever: HybridRetriever) -> Dict:
    """
    Retrieve documents using hybrid search.
    """
    docs = retriever.search(state["question"])

    # Normalize to your expected internal format
    documents = [
        {
            "text": doc.page_content,
            "metadata": doc.metadata,
        }
        for doc in docs
    ]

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

    # Keep full conversation history for LangSmith UI
    current_messages = state.get("messages", [])

    return {
        **state,
        "generation": answer,
        "messages": current_messages + [AIMessage(content=answer)],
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
    workflow.add_node("handle_conversation", handle_conversation)
    workflow.add_node("retrieve", lambda s: retrieve_documents(s, retriever))
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("check_hallucination", check_hallucination)
    workflow.add_node("grade_answer", grade_answer)
    workflow.add_node("increment_retries", increment_retries)

    workflow.add_edge(START, "normalize")

    # Route based on query type
    workflow.add_conditional_edges(
        "normalize",
        is_conversational,
        {"conversational": "handle_conversation", "policy_query": "retrieve"},
    )

    # Conversational path ends immediately
    workflow.add_edge("handle_conversation", END)

    # Policy query path continues through RAG pipeline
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
