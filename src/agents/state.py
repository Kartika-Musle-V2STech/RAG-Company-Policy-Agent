"""
Graph state schema for RAG workflow
"""

from typing import TypedDict, List, Dict


class GraphState(TypedDict):
    """Represents the graph state"""

    question: str
    generation: str
    documents: List[Dict]
    retries: int
