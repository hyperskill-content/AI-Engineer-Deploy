"""
FastAPI web service for the smartphone recommendation assistant.

The main web application sends each user question to POST /ask with the
user's ID and session ID, and shows the returned answer in its UI.

Run locally with:
    uv run python main.py
then open http://localhost:8000/docs to try the endpoint.
"""
import logging
from contextlib import asynccontextmanager

import dotenv

# Load environment variables before importing modules that create clients
dotenv.load_dotenv()

import openai  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from langfuse import get_client  # noqa: E402

from assistant import SmartphoneAssistant  # noqa: E402
from schemas import QueryRequest, QueryResponse  # noqa: E402

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Set up shared resources when the server starts and clean up on shutdown.

    The assistant fetches prompts from Langfuse and loads the guardrails
    config, so it is built once here and shared by every request. On
    shutdown, buffered Langfuse traces are flushed so none are lost.

    :param
        app (FastAPI): The application being started.
    """
    app.state.assistant = SmartphoneAssistant()
    yield
    get_client().flush()


app = FastAPI(
    title="Smartphone Assistant API",
    description="Recommends smartphones from the store catalog.",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict:
    """
    Report that the service is running (for load balancers and containers).

    :returns
        dict: {"status": "ok"}.
    """
    return {"status": "ok"}


@app.post("/ask", response_model=QueryResponse)
async def ask(query: QueryRequest, request: Request) -> QueryResponse:
    """
    Answer one user question.

    :param
        query (QueryRequest): The question plus the user and session IDs.
        request (Request): Incoming request, used to reach the shared assistant.

    :returns
        QueryResponse: The answer, and whether the guardrail blocked the question.

    :raises
        HTTPException: 429 if the LLM proxy rejects the call for rate or
            budget limits, 502 for other LLM proxy errors, 500 otherwise.
    """
    assistant: SmartphoneAssistant = request.app.state.assistant
    try:
        result = await assistant.answer(query.user_input, query.user_id, query.session_id)
    except openai.RateLimitError as e:
        logger.warning("LLM rate or budget limit reached: %s", e)
        raise HTTPException(status_code=429, detail="Usage limit reached. Please try again later.")
    except openai.APIError as e:
        logger.exception("LLM proxy error")
        raise HTTPException(status_code=502, detail="The language model service returned an error.") from e
    except Exception as e:
        logger.exception("Unexpected error while answering")
        raise HTTPException(status_code=500, detail="An unexpected error occurred.") from e

    return QueryResponse(
        response=result.response,
        blocked=result.blocked,
        user_id=query.user_id,
        session_id=query.session_id,
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
