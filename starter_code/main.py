# Start from the last coding stage of the previous LLM evals project
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import dotenv
import openai
import redis.exceptions
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.prompts import MessagesPlaceholder, ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_redis import RedisChatMessageHistory
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langfuse import observe, propagate_attributes, get_client
from langfuse.langchain import CallbackHandler
from nemoguardrails import RailsConfig
from nemoguardrails.integrations.langchain.runnable_rails import RunnableRails
from nemoguardrails.rails.llm.options import GenerationOptions
from pydantic import BaseModel, Field
from redis import Redis

# Load environment variables from .env file
dotenv.load_dotenv()

logger = logging.getLogger(__name__)
# NeMo Guardrails logs a full traceback for every failed LLM call before re-raising it;
# the /ask handler already logs each failure once, so keep only NeMo's critical messages
logging.getLogger("nemoguardrails").setLevel(logging.CRITICAL)

# Paths are resolved from this file, so the app works from any working directory
BASE_DIR = Path(__file__).resolve().parent
GUARDRAILS_CONFIG_PATH = BASE_DIR / "config"
DATASET_PATH = BASE_DIR / "datasets" / "smartphones.json"

# Initialize the LLM with OpenAI API credentials (substitute for other models)
# Without a timeout a stalled gateway call would hold a request (and a worker thread) forever.
# With these values a model call fails after at most two 30-second attempts and /ask returns 503.
LLM_TIMEOUT_SECONDS = 30
LLM_MAX_RETRIES = 1

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    timeout=LLM_TIMEOUT_SECONDS,
    max_retries=LLM_MAX_RETRIES,
)

# Initialize the embeddings model with OpenAI API credentials
embeddings_model = OpenAIEmbeddings(
    model=os.getenv("OPENAI_EMBEDDINGS_MODEL"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    timeout=LLM_TIMEOUT_SECONDS,
    max_retries=LLM_MAX_RETRIES,
)

# Redis configuration
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6380/0")
CHAT_HISTORY_TTL_SECONDS = 3600  # Messages expire after 1 hour

# Initialize Langfuse client
langfuse = get_client()

# One Langfuse callback handler for the whole process; it attaches every LangChain run
# to whichever span is current, so it carries no per-request state
langfuse_handler = CallbackHandler()


# ---------------------------
# Load JSON Data and Build Qdrant Vector Store
# ---------------------------

@observe(name="embed_documents")
def embed_documents(json_path: str) -> QdrantVectorStore | list:
    """
    Load JSON data from the smartphones.json file and convert each entry to a Document.
    :param
        json_path (str): Path to the JSON file containing smartphone data.

    :returns
        QdrantVectorStore | list: A Qdrant vector store built from the smartphone documents,
            or an empty list if an error occurs.
    """
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file {json_path} was not found.")
        return []
    except json.JSONDecodeError as jde:
        print(f"Error decoding JSON from file {json_path}: {jde}")
        return []
    except Exception as e:
        print(f"An unexpected error occurred while reading {json_path}: {e}")
        return []

    documents = []
    for entry in data:
        # Build a readable content string from the JSON entry
        content = (
            f"Model: {entry.get('model', '')}\n"
            f"Price: {entry.get('price', '')}\n"
            f"Rating: {entry.get('rating', '')}\n"
            f"SIM: {entry.get('sim', '')}\n"
            f"Processor: {entry.get('processor', '')}\n"
            f"RAM: {entry.get('ram', '')}\n"
            f"Battery: {entry.get('battery', '')}\n"
            f"Display: {entry.get('display', '')}\n"
            f"Camera: {entry.get('camera', '')}\n"
            f"Card: {entry.get('card', '')}\n"
            f"OS: {entry.get('os', '')}\n"
            f"In Stock: {entry.get('in_stock', '')}"
        )
        documents.append(Document(page_content=content))

    try:
        collection_name = "smartphones"
        qdrant_client = QdrantClient("http://localhost:6333")

        collection_exists = qdrant_client.collection_exists(collection_name=collection_name)
        if not collection_exists:
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=1536,
                    distance=Distance.COSINE,
                ),
            )

            qdrant_store = QdrantVectorStore(
                client=qdrant_client,
                collection_name=collection_name,
                embedding=embeddings_model
            )

            qdrant_store.add_documents(documents=documents)

            return qdrant_store

        # no need to create a vector store every time
        else:
            qdrant_store = QdrantVectorStore.from_existing_collection(
                embedding=embeddings_model,
                collection_name=collection_name,
            )

            return qdrant_store

    except Exception as e:
        print(f"Error initializing the vector store: {e}")
        return []


# The vector store is built on first use (the first SmartphoneInfo tool call), not at import time:
# the service starts even if Qdrant is not reachable yet, and a failed attempt is retried
# on the next call instead of leaving the process without a store until it is restarted
_product_db: QdrantVectorStore | None = None
_product_db_lock = threading.Lock()


def get_product_db() -> QdrantVectorStore:
    """
    Return the vector store, building it on the first call.

    :returns
        QdrantVectorStore: The store shared by all requests of this process.

    :raises
        RuntimeError: If the store could not be initialized (nothing is cached in that case).
    """
    global _product_db
    if _product_db is None:
        # Requests run in several threads: the lock makes sure only one of them builds the store
        with _product_db_lock:
            # Check again, another thread may have built it while this one waited for the lock
            if _product_db is None:
                store = embed_documents(str(DATASET_PATH))
                if not store:
                    raise RuntimeError("The vector store could not be initialized.")
                _product_db = store
    return _product_db


# ---------------------------
# Tool Definitions
# ---------------------------
@tool("SmartphoneInfo")
def smartphone_info_tool(model: str) -> str:
    """
    Retrieves information about a smartphone model from the product database.

    :param
        model (str): The smartphone model to search for.

    :returns
        str: The smartphone's specifications, price, and availability,
             or an error message if not found or if an error occurs.
    """
    try:
        results = get_product_db().similarity_search(model, k=1)
        if not results:
            print(f"Info: No results found for model: {model}")
            return "Could not find information for the specified model."
        info = results[0].page_content
        return info
    except Exception as e:
        return f"Error during smartphone information retrieval for model {model}: {e}"


# ---------------------------
# Tool Call Handling and Response Generation
# ---------------------------
@observe(name="generate_context")
def generate_context(ai_message: AIMessage, conversation: list, config: dict | None = None) -> None:
    """
    Process tool calls from the language model and append their responses as ToolMessage objects
    to the conversation history in place.

    :param
        ai_message (AIMessage): The language model's output message containing tool_calls.
        conversation (list): The current conversation history (in-memory for this turn).
        config (dict | None): Optional configuration dictionary containing callbacks for tracing.

    :returns
        None. The conversation list is updated in place.
    """
    # construct the conversation history with the AI message containing tool calls
    conversation.append(ai_message)

    # Check if the AI message has any tool calls
    if not hasattr(ai_message, "tool_calls") or not ai_message.tool_calls:
        conversation.append(
            AIMessage(
                content="No tool calls found. Please ensure the model is configured to use tools."
            )
        )

    try:
        # Process each tool call, invoke the appropriate tool, and append the result to the conversation
        # a message with tool calls is expected to be followed by tool responses
        for tool_call in ai_message.tool_calls:
            if tool_call["name"] == "SmartphoneInfo":
                # Pass config with callbacks to ensure tool invocation is traced
                tool_output = smartphone_info_tool.invoke(tool_call, config=config)
                conversation.append(tool_output)

    except Exception as e:
        print(f"An error occurred while processing tool calls: {e}")
        conversation.append(
            AIMessage(
                content=f"An error occurred while processing tool calls: {e}"
            )
        )


# ---------------------------
# Chains
# ---------------------------
# Message trimmer for the context chain to limit token usage
trimmer = trim_messages(
    strategy="last",  # Keep the most recent messages
    # An approximate counter works for any model name; `token_counter=llm` needs tiktoken to know
    # the model and fails for gateway-style names such as "openai/gpt-4o-mini" (OpenRouter)
    token_counter=count_tokens_approximately,
    max_tokens=500,  # Maximum tokens for conversation history
    start_on="human",  # Start trimmed history with a human message
    end_on=("human", "tool"),  # End on human or tool message
    include_system=True,  # Always include system message
)


def build_chains(user_id: str) -> tuple:
    """
    Build the two chains for one request.

    Prompts are fetched through the Langfuse client, which caches them in memory (60 s by default)
    and refreshes them in the background. Fetching per request therefore costs no network call,
    and a new production prompt version is picked up without restarting the service.

    :param
        user_id (str): Sent to the LLM gateway as the OpenAI `user` field, so LiteLLM can
            attribute usage and budgets to the end user.

    :returns
        tuple: (context_chain, review_chain)
    """
    context_lf_prompt = langfuse.get_prompt("context_system_prompt")
    review_lf_prompt = langfuse.get_prompt("review_system_prompt")

    # Extract the first message (system message) and add MessagesPlaceholder for conversation history
    context_prompt = ChatPromptTemplate.from_messages([
        context_lf_prompt.get_langchain_prompt()[0],
        MessagesPlaceholder(variable_name="conversation"),
    ])
    context_prompt.metadata = {"langfuse_prompt": context_lf_prompt}

    review_prompt = ChatPromptTemplate.from_messages([
        review_lf_prompt.get_langchain_prompt()[0],
        MessagesPlaceholder(variable_name="conversation"),
    ])
    review_prompt.metadata = {"langfuse_prompt": review_lf_prompt}

    # The LLM only needs one tool now
    llm_with_tools = llm.bind_tools([smartphone_info_tool], user=user_id)

    # Trimmer only on context_chain to manage tool call context
    context_chain = context_prompt | trimmer | llm_with_tools
    review_chain = review_prompt | llm.bind(user=user_id)

    return context_chain, review_chain


# ---------------------------
# API: Application, Schemas and Endpoint
# ---------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Create the objects every request shares, once per server process, and clean up on shutdown.
    """
    # Guardrails for input validation only; they use the same LLM as the rest of the app
    guardrails_config = RailsConfig.from_path(str(GUARDRAILS_CONFIG_PATH))
    rails_llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        api_key=os.getenv("OPENAI_API_KEY"),
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=LLM_MAX_RETRIES,
        callbacks=[langfuse_handler],  # so the guardrail check shows up in the trace
    )
    app.state.input_rails = RunnableRails(guardrails_config, llm=rails_llm, input_key="user_input")

    # One Redis client (a thread-safe connection pool) shared by all requests
    app.state.redis_client = Redis.from_url(REDIS_URL)

    yield

    app.state.redis_client.close()
    # Send the traces that are still buffered before the process exits
    langfuse.flush()


# The session ID becomes part of the Redis keys and of the search query that reads the history
# back. Some characters (for example "," or "`") make stored messages unreadable, so only a
# safe set is accepted instead of losing the chat history silently.
SessionId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_.:@-]+$",
        description="ID of the chat session: letters, digits and _ . : @ -",
    ),
]


class QueryRequest(BaseModel):
    """Body of POST /ask, sent by the main application for every user question."""
    user_input: str = Field(min_length=1, max_length=2000, description="The user's question")
    user_id: str = Field(min_length=1, max_length=128, description="ID of the signed-in user")
    session_id: SessionId


class QueryResponse(BaseModel):
    """Body returned by POST /ask."""
    response: str


class FeedbackRequest(BaseModel):
    """Body of POST /feedback: the user's verdict on a whole conversation."""
    session_id: SessionId
    helpful: bool = Field(description="Was the conversation helpful?")
    comment: str | None = Field(default=None, max_length=1000, description="Optional reason for the answer")


class StatusResponse(BaseModel):
    """Body returned by GET /health and POST /feedback."""
    status: str


app = FastAPI(
    title="Smartphone Assistant API",
    description="Answers questions about smartphones: features, comparisons and recommendations.",
    version="0.1.0",
    lifespan=lifespan,
)


def classify_error(error: Exception) -> tuple[int, str]:
    """
    Map an error raised while answering a question to an HTTP status code and a message
    that is safe to show to the client (no internal details).

    The original error may be wrapped by LangChain or NeMo Guardrails, so the whole
    exception chain is inspected.

    :param
        error (Exception): The exception raised while handling the request.

    :returns
        tuple[int, str]: (status code, client-facing message)
    """
    current = error
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current)
        status = getattr(current, "status_code", None)
        # Per-user budget rejection (LiteLLM proxy)
        if "budget_exceeded" in text or "Budget has been exceeded" in text:
            return 429, "You have reached the usage limit for now. Please try again later."
        # Rate limit of the LLM gateway (OpenRouter, LiteLLM)
        if status == 429 or "Rate limit exceeded" in text:
            return 429, "Too many requests right now. Please wait a minute and try again."
        # 402: the service's own gateway account is out of credits (OpenRouter). The user cannot
        # fix that, so it is reported as an unavailable dependency
        if status == 402:
            return 503, "A service the assistant depends on is unavailable. Please try again later."
        # A dependency (LLM gateway or Redis) cannot be reached or is failing
        if isinstance(current, (
            openai.APIConnectionError,
            openai.InternalServerError,
            redis.exceptions.ConnectionError,
            redis.exceptions.TimeoutError,
        )):
            return 503, "A service the assistant depends on is unavailable. Please try again later."
        current = current.__cause__ or current.__context__
    return 500, "Internal server error."


async def check_input(query: QueryRequest, input_rails: RunnableRails, span) -> str | None:
    """
    Run the input guardrail on the user's message.

    NeMo Guardrails is asynchronous inside, and its LLM client keeps a connection pool that
    belongs to one event loop. It is therefore awaited here, on the server's own event loop.
    (Its synchronous `generate()` would start a separate loop in every worker thread and share
    the pool between them, which makes concurrent requests hang.)

    :param
        query (QueryRequest): The validated request body.
        input_rails (RunnableRails): The guardrails shared by all requests.
        span: The Langfuse span of this request.

    :returns
        str | None: The refusal text if the message is blocked, otherwise None.
    """
    validation_result = await input_rails.rails.generate_async(
        messages=[{"role": "user", "content": query.user_input}],
        options=GenerationOptions(
            rails=["input"],
            output_vars=["allowed", "triggered_input_rail", "bot_message"],
        ),
    )

    validation_context = validation_result.output_data or {}
    rail_triggered = validation_context.get("allowed") is False or bool(
        validation_context.get("triggered_input_rail")
    )

    if not rail_triggered:
        return None

    # Rail triggered - the caller skips further processing and nothing is saved to Redis
    span.update(
        level="WARNING",
        status_message="Blocked by input rail",
        metadata={"triggered_input_rail": validation_context.get("triggered_input_rail")},
    )
    return validation_result.response[0]["content"]


def generate_answer(query: QueryRequest, redis_client: Redis) -> str:
    """
    Answer a question that passed the guardrail: chat history, context retrieval through
    the tool, final answer. All calls here are blocking, so it runs in a worker thread.

    :param
        query (QueryRequest): The validated request body.
        redis_client (Redis): The Redis client shared by all requests.

    :returns
        str: The assistant's answer.
    """
    # Chat history of this session, with TTL
    redis_history = RedisChatMessageHistory(
        session_id=query.session_id,
        redis_client=redis_client,
        ttl=CHAT_HISTORY_TTL_SECONDS,
    )

    # Load conversation history from Redis and add the new user message (in memory for this turn)
    conversation = list(redis_history.messages)
    user_message = HumanMessage(query.user_input)
    conversation.append(user_message)

    context_chain, review_chain = build_chains(query.user_id)

    # Context chain invocation (with trimmer to limit tokens)
    ai_with_tools = context_chain.invoke(
        {"user_input": query.user_input, "conversation": conversation},
        config={
            "run_name": "context",
            "callbacks": [langfuse_handler]
        }
    )

    # Process tool calls and add results to in-memory conversation
    # Pass config with callbacks to ensure tool invocations are traced
    generate_context(
        ai_with_tools,
        conversation,
        config={"callbacks": [langfuse_handler]}
    )

    # Final response chain invocation
    response = review_chain.invoke(
        {"user_id": query.user_id, "user_input": query.user_input, "conversation": conversation},
        config={
            "run_name": "final-response",
            "callbacks": [langfuse_handler]
        }
    )

    # Save ONLY clean messages to Redis (user input and final AI response)
    # Tool calls and intermediate messages are NOT saved
    redis_history.add_message(user_message)
    redis_history.add_message(response)

    return response.content


# The endpoint is async because the guardrail is awaited on the event loop. The rest of the
# pipeline makes blocking calls (LLM, Redis, Qdrant), so it is handed to a worker thread:
# the event loop is never stalled and other requests keep being served
@app.post(
    "/ask",
    response_model=QueryResponse,
    responses={
        429: {"description": "The user's LLM budget or rate limit is exhausted"},
        503: {"description": "A dependency (LLM gateway or Redis) is unavailable"},
    },
)
async def ask(query: QueryRequest, request: Request) -> QueryResponse:
    """Answer one user question, using the chat history of the given session."""
    # Create a parent span for this user query to group all chain invocations
    with langfuse.start_as_current_observation(
        as_type="span",
        name="user-query",
        input=query.user_input
    ) as span:
        # Propagate trace attributes to all child observations
        with propagate_attributes(
            session_id=query.session_id,
            user_id=query.user_id
        ):
            try:
                answer = await check_input(query, request.app.state.input_rails, span)
                if answer is None:
                    # The worker thread inherits the current context, so its Langfuse
                    # observations stay inside this request's span
                    answer = await run_in_threadpool(
                        generate_answer, query, request.app.state.redis_client
                    )
            except Exception as error:
                status_code, detail = classify_error(error)
                if status_code == 429:
                    logger.warning("POST /ask rejected for user %s: %s", query.user_id, detail)
                else:
                    logger.exception("POST /ask failed (session %s)", query.session_id)
                # Keep the real cause in the trace, send only the safe message to the client
                span.update(
                    output=detail,
                    level="ERROR",
                    status_message=f"{type(error).__name__}: {error}"[:500],
                )
                raise HTTPException(status_code=status_code, detail=detail) from error

        # Set the output on the parent span
        span.update(output=answer)

    return QueryResponse(response=answer)


@app.post("/feedback", response_model=StatusResponse, status_code=202)
def feedback(body: FeedbackRequest) -> StatusResponse:
    """
    Record the user's feedback about a whole conversation as a session-level score in Langfuse.

    The score is queued and sent in the background, hence 202 Accepted.
    """
    langfuse.create_score(
        session_id=body.session_id,
        name="conversation_usefulness",
        value="Yes" if body.helpful else "No",
        data_type="CATEGORICAL",
        comment=(body.comment or "").strip() or None,
    )
    return StatusResponse(status="accepted")


@app.get("/health", response_model=StatusResponse)
def health() -> StatusResponse:
    """Liveness check: the process is up and serving. It calls no model or database."""
    return StatusResponse(status="ok")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
