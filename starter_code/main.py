# Start from the last coding stage of the previous LLM evals project
import json
import os

import dotenv
from fastapi import FastAPI
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, trim_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_redis import RedisChatMessageHistory
from langfuse import get_client, observe, propagate_attributes
from langfuse.langchain import CallbackHandler
from nemoguardrails import RailsConfig
from nemoguardrails.integrations.langchain.runnable_rails import RunnableRails
from nemoguardrails.rails.llm.options import GenerationOptions
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import uvicorn

# Load environment variables from .env file
dotenv.load_dotenv()

# Initialize the LLM with OpenAI API credentials (substitute for other models)
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

# Initialize the embeddings model with OpenAI API credentials
embeddings_model = OpenAIEmbeddings(
    model=os.getenv("OPENAI_EMBEDDINGS_MODEL"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    show_progress_bar=True,
)

# Redis configuration
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6380/0")

# Initialize Langfuse client
langfuse = get_client()

# Lazy vector store cache (populated when SmartphonesInfo is called)
product_db: QdrantVectorStore | list | None = None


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
        qdrant_url = os.getenv("QDRANT_URL", "http://host.docker.internal:6333")
        qdrant_client = QdrantClient(url=qdrant_url, api_key=os.getenv("QDRANT_API_KEY"))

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
                embedding=embeddings_model,
            )

            qdrant_store.add_documents(documents=documents)
            return qdrant_store

        # Reuse existing collection without re-embedding every time.
        # Pass the configured client so QDRANT_URL / QDRANT_API_KEY are honoured
        # (from_existing_collection would silently fall back to localhost).
        return QdrantVectorStore(
            client=qdrant_client,
            collection_name=collection_name,
            embedding=embeddings_model,
        )

    except Exception as e:
        print(f"Error initializing the vector store: {e}")
        return []


# ---------------------------
# Tool Definitions
# ---------------------------

@tool("SmartphonesInfo")
def smartphones_info_tool(model: str) -> str:
    """
    Retrieves information about a smartphone model from the product database.

    :param
        model (str): The smartphone model to search for.

    :returns
        str: The smartphone's specifications, price, and availability,
             or an error message if not found or if an error occurs.
    """
    global product_db
    try:
        if product_db is None or isinstance(product_db, list):
            product_db = embed_documents("datasets/smartphones.json")

        if not isinstance(product_db, QdrantVectorStore):
            return "Product database is currently unavailable."

        results = product_db.similarity_search(model, k=1)
        if not results:
            print(f"Info: No results found for model: {model}")
            return "Could not find information for the specified model."
        return results[0].page_content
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
    conversation.append(ai_message)

    if not hasattr(ai_message, "tool_calls") or not ai_message.tool_calls:
        conversation.append(
            AIMessage(
                content="No tool calls found. Please ensure the model is configured to use tools."
            )
        )

    try:
        for tool_call in ai_message.tool_calls:
            if tool_call["name"] == "SmartphonesInfo":
                tool_output = smartphones_info_tool.invoke(tool_call, config=config)
                conversation.append(tool_output)

    except Exception as e:
        print(f"An error occurred while processing tool calls: {e}")
        conversation.append(
            AIMessage(
                content=f"An error occurred while processing tool calls: {e}"
            )
        )


# ---------------------------
# Chains, Guardrails, and Observability Setup
# ---------------------------

tools = [smartphones_info_tool]
llm_with_tools = llm.bind_tools(tools)

# Fetch prompts from Langfuse
context_lf_prompt = langfuse.get_prompt("context_system_prompt")
review_lf_prompt = langfuse.get_prompt("review_system_prompt")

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

# Trim conversation history on the context chain to manage token usage
trimmer = trim_messages(
    strategy="last",
    token_counter=llm,
    max_tokens=500,
    start_on="human",
    end_on=("human", "tool"),
    include_system=True,
)

context_chain = context_prompt | trimmer | llm_with_tools
review_chain = review_prompt | llm

# Load NeMo Guardrails configuration for input validation
guardrails_config = RailsConfig.from_path("config/")
input_rails = RunnableRails(guardrails_config, input_key="user_input")

# Initialize the Langfuse callback handler
langfuse_handler = CallbackHandler()


# ---------------------------
# Request Handler & FastAPI App
# ---------------------------

def handle_query(user_input: str, user_id: str, session_id: str) -> str:
    """
    Execute a single assistant turn for a given user and session.
    """
    redis_history = RedisChatMessageHistory(
        session_id=session_id,
        redis_url=REDIS_URL,
        ttl=3600,
    )

    conversation = list(redis_history.messages)
    user_message = HumanMessage(user_input)
    conversation.append(user_message)

    with langfuse.start_as_current_observation(
        as_type="span",
        name="user-query",
        input=user_input,
    ) as span:
        with propagate_attributes(
            session_id=session_id,
            user_id=user_id,
        ):
            validation_result = input_rails.rails.generate(
                messages=[{"role": "user", "content": user_input}],
                options=GenerationOptions(
                    rails=["input"],
                    output_vars=["allowed", "triggered_input_rail", "bot_message"],
                ),
            )

            validation_context = validation_result.output_data or {}
            rail_triggered = validation_context.get("allowed") is False or bool(
                validation_context.get("triggered_input_rail")
            )

            if rail_triggered:
                rail_response = validation_result.response[0]["content"]
                span.update(
                    output=rail_response,
                    metadata={"triggered_input_rail": validation_context.get("triggered_input_rail")},
                )
                return rail_response

            ai_with_tools = context_chain.invoke(
                {"user_input": user_input, "conversation": conversation},
                config={
                    "run_name": "context",
                    "callbacks": [langfuse_handler],
                },
            )

            generate_context(
                ai_with_tools,
                conversation,
                config={"callbacks": [langfuse_handler]},
            )

            response = review_chain.invoke(
                {"user_id": user_id, "user_input": user_input, "conversation": conversation},
                config={
                    "run_name": "final-response",
                    "callbacks": [langfuse_handler],
                },
            )

        span.update(output=response.content)

    redis_history.add_message(user_message)
    redis_history.add_message(response)
    return response.content


app = FastAPI()


class QueryRequest(BaseModel):
    user_input: str
    user_id: str
    session_id: str


@app.post("/ask")
def ask(req: QueryRequest):
    reply = handle_query(req.user_input, req.user_id, req.session_id)
    return {"response": reply}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
