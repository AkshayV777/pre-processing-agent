from __future__ import annotations

import os
from typing import Union

from dotenv import load_dotenv
from fastapi import FastAPI
from langserve import add_routes

from preprocess_agent.agent import build_agent_runnable
from preprocess_agent.pipeline import run_preprocessing_pipeline
from preprocess_agent.schemas import PreprocessRequest, PreprocessResponse

load_dotenv()


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _normalize_langsmith_env() -> None:
    """
    Prefer LANGSMITH_* variables, but also populate LANGCHAIN_* aliases
    for compatibility with components that still read the older names.
    """
    if os.getenv("LANGCHAIN_API_KEY") is None and os.getenv("LANGSMITH_API_KEY"):
        os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]
    if os.getenv("LANGCHAIN_PROJECT") is None and os.getenv("LANGSMITH_PROJECT"):
        os.environ["LANGCHAIN_PROJECT"] = os.environ["LANGSMITH_PROJECT"]
    if os.getenv("LANGCHAIN_TRACING_V2") is None and os.getenv("LANGSMITH_TRACING"):
        os.environ["LANGCHAIN_TRACING_V2"] = "true" if _is_truthy(os.getenv("LANGSMITH_TRACING")) else "false"


_normalize_langsmith_env()

app = FastAPI(
    title="Dataset Preprocessing Agent",
    version="0.1.0",
    description="LangGraph-powered preprocessing service for tabular datasets.",
)

agent_runnable = build_agent_runnable()
add_routes(app, agent_runnable, path="/agent")


@app.get("/health")
def healthcheck() -> dict[str, Union[str, bool]]:
    return {
        "status": "ok",
        "langsmith_tracing": _is_truthy(os.getenv("LANGSMITH_TRACING"))
        or _is_truthy(os.getenv("LANGCHAIN_TRACING_V2")),
    }


@app.post("/preprocess", response_model=PreprocessResponse)
def preprocess_dataset(request: PreprocessRequest) -> PreprocessResponse:
    return run_preprocessing_pipeline(request)
