from typing import TypedDict, List
from langchain_core.messages import BaseMessage


class GraphState(TypedDict, total=False):

    messages: List[BaseMessage]

    question: str
    documents: list
    generation: str
    retries: int
    hallucination_check: str
    answer_useful: str
