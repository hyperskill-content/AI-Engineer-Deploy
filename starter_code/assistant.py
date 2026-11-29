"""
Smartphone recommendation assistant: answers one user question per call.

This holds the LLM logic that used to live in the CLI loop of main.py. Each
call to `SmartphoneAssistant.answer` handles a single conversation turn:

1. Load the session's chat history from Redis.
2. Check the question against the NeMo Guardrails input rail.
3. Run the context chain, which decides which smartphones to look up.
4. Run the SmartphoneInfo tool calls against the Qdrant product database.
5. Run the review chain, which writes the final answer.
6. Save the question and answer to Redis.

Everything in a turn is grouped under one Langfuse span tagged with the
user and session IDs.
"""
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, trim_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_redis import RedisChatMessageHistory
from langfuse import get_client, observe, propagate_attributes
from langfuse.langchain import CallbackHandler
from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import GenerationOptions

from vector_store import get_product_store

# Paths are resolved relative to this file so the app works no matter which
# directory it is started from (for example inside a Docker container)
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "datasets" / "smartphones.json"
GUARDRAILS_CONFIG_PATH = BASE_DIR / "config"

# Names of the chat prompts stored in Langfuse (also used by
# scripts/copy_langfuse_prompts.py to move them to a new Langfuse project)
CONTEXT_PROMPT_NAME = "context_system_prompt"
REVIEW_PROMPT_NAME = "review_system_prompt"
PROMPT_NAMES = (CONTEXT_PROMPT_NAME, REVIEW_PROMPT_NAME)

# Chat history settings
DEFAULT_REDIS_URL = "redis://localhost:6380/0"
CHAT_HISTORY_TTL_S = 3600  # Messages expire after 1 hour (seconds)
MAX_HISTORY_TOKENS = 500  # Token budget for history sent to the context chain (tokens)


@dataclass
class TurnResult:
    """
    Outcome of one conversation turn.

    Attributes:
        response (str): Text to show the user.
        blocked (bool): True if the input guardrail rejected the question.
    """
    response: str
    blocked: bool = False


@dataclass
class InputCheck:
    """
    Outcome of the input guardrail check.

    Attributes:
        blocked (bool): True if the question should not be answered.
        message (str): The guardrail's refusal message ("" when allowed).
        triggered_rail (str | None): Name of the rail that blocked the input.
    """
    blocked: bool
    message: str = ""
    triggered_rail: str | None = None


# ---------------------------
# Model clients
# ---------------------------
def create_chat_model() -> ChatOpenAI:
    """
    Create the chat model client from the OPENAI_* environment variables.

    Requests go to the LiteLLM proxy at OPENAI_BASE_URL, which speaks the
    OpenAI API.

    :returns
        ChatOpenAI: Chat model client.
    """
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        api_key=os.getenv("OPENAI_API_KEY"),
    )


@lru_cache(maxsize=1)
def get_embeddings_model() -> OpenAIEmbeddings:
    """
    Return the shared embeddings model client, creating it on first use.

    It is cached so the vector store and every tool call reuse one client.

    :returns
        OpenAIEmbeddings: Embeddings model client.
    """
    return OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDINGS_MODEL"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        api_key=os.getenv("OPENAI_API_KEY"),
    )


# ---------------------------
# Tool definitions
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
    # Note: the docstring above is sent to the LLM as the tool description,
    # so it is written for the model rather than for developers.
    try:
        # The vector store is built (or connected to) on the first tool call
        # and reused afterwards
        product_db = get_product_store(str(DATASET_PATH), get_embeddings_model())
        results = product_db.similarity_search(model, k=1)
        if not results:
            print(f"Info: No results found for model: {model}")
            return "Could not find information for the specified model."
        return results[0].page_content
    except Exception as e:
        return f"Error during smartphone information retrieval for model {model}: {e}"


@observe(name="generate_context")
async def generate_context(ai_message: AIMessage, conversation: list, config: dict | None = None) -> None:
    """
    Run the tool calls requested by the language model and append their
    results as ToolMessage objects to the conversation, in place.

    :param
        ai_message (AIMessage): The context chain's output, containing tool_calls.
        conversation (list): The in-memory conversation for this turn.
        config (dict | None): Optional run config with callbacks for tracing.

    :returns
        None. The conversation list is updated in place.
    """
    # A message with tool calls must be followed by the matching tool
    # responses, so add the AI message to the conversation first
    conversation.append(ai_message)

    # If the model did not ask for any tool, tell the review chain so
    if not getattr(ai_message, "tool_calls", None):
        conversation.append(
            AIMessage(content="No tool calls found. Please ensure the model is configured to use tools.")
        )
        return

    try:
        for tool_call in ai_message.tool_calls:
            if tool_call["name"] == "SmartphoneInfo":
                # Passing the whole tool_call returns a ToolMessage linked to
                # the call ID; passing config keeps the tool run in the trace
                tool_output = await smartphone_info_tool.ainvoke(tool_call, config=config)
                conversation.append(tool_output)
    except Exception as e:
        print(f"An error occurred while processing tool calls: {e}")
        conversation.append(AIMessage(content=f"An error occurred while processing tool calls: {e}"))


# ---------------------------
# Chat history
# ---------------------------
def create_chat_history(session_id: str) -> RedisChatMessageHistory:
    """
    Open the Redis chat history for one session.

    :param
        session_id (str): Session whose messages to read and write.

    :returns
        RedisChatMessageHistory: History whose messages expire after
            CHAT_HISTORY_TTL_S seconds.
    """
    return RedisChatMessageHistory(
        session_id=session_id,
        redis_url=os.getenv("REDIS_URL", DEFAULT_REDIS_URL),
        ttl=CHAT_HISTORY_TTL_S,
    )


# ---------------------------
# Assistant
# ---------------------------
class SmartphoneAssistant:
    """
    Answers smartphone questions using the prompts, chains and guardrails
    that are set up once when the API starts and shared by every request.
    """

    def __init__(self) -> None:
        """
        Fetch the prompts from Langfuse and build the chains and guardrails.

        This makes network calls (Langfuse), so create one instance at
        startup rather than one per request.
        """
        self.langfuse = get_client()
        self.llm = create_chat_model()

        # Only one tool is needed now that the API handles one turn per
        # request (the old EndSession tool was removed)
        self.llm_with_tools = self.llm.bind_tools([smartphone_info_tool])

        self.context_prompt = self._load_chat_prompt(CONTEXT_PROMPT_NAME)
        self.review_prompt = self._load_chat_prompt(REVIEW_PROMPT_NAME)

        # Trim the history sent to the context chain to limit token usage
        self.trimmer = trim_messages(
            strategy="last",  # Keep the most recent messages
            token_counter=self.llm,  # Use the LLM's tokenizer to count tokens
            max_tokens=MAX_HISTORY_TOKENS,
            start_on="human",  # Start trimmed history with a human message
            end_on=("human", "tool"),  # End on a human or tool message
            include_system=True,  # Always keep the system message
        )

        # NeMo Guardrails, used for input validation only
        self.rails = LLMRails(RailsConfig.from_path(str(GUARDRAILS_CONFIG_PATH)))

    def _load_chat_prompt(self, name: str) -> ChatPromptTemplate:
        """
        Fetch a chat prompt from Langfuse and add a slot for the conversation.

        :param
            name (str): Name of the chat prompt in Langfuse.

        :returns
            ChatPromptTemplate: The prompt's system message followed by a
                `conversation` placeholder. The Langfuse prompt is attached as
                metadata so generations are linked to the prompt version.
        """
        lf_prompt = self.langfuse.get_prompt(name)
        prompt = ChatPromptTemplate.from_messages([
            lf_prompt.get_langchain_prompt()[0],
            MessagesPlaceholder(variable_name="conversation"),
        ])
        prompt.metadata = {"langfuse_prompt": lf_prompt}
        return prompt

    async def check_input(self, user_input: str) -> InputCheck:
        """
        Run only the input rails on the user's question.

        :param
            user_input (str): The user's question.

        :returns
            InputCheck: Whether the question was blocked, and the refusal
                message and rail name if it was.
        """
        result = await self.rails.generate_async(
            messages=[{"role": "user", "content": user_input}],
            options=GenerationOptions(
                rails=["input"],
                output_vars=["allowed", "triggered_input_rail", "bot_message"],
            ),
        )
        context = result.output_data or {}
        triggered_rail = context.get("triggered_input_rail")
        blocked = context.get("allowed") is False or bool(triggered_rail)
        if not blocked:
            return InputCheck(blocked=False)
        return InputCheck(blocked=True, message=result.response[0]["content"], triggered_rail=triggered_rail)

    async def generate_response(
        self, conversation: list[BaseMessage], user_input: str, user_id: str, callbacks: list
    ) -> AIMessage:
        """
        Produce the final answer: context chain, tool calls, then review chain.

        :param
            conversation (list[BaseMessage]): History plus the new question.
                Tool messages are appended to it in place.
            user_input (str): The user's question.
            user_id (str): The user's ID. Used by the review prompt and sent to
                LiteLLM as the `user` field so spend is tracked per user.
            callbacks (list): LangChain callbacks (the Langfuse handler).

        :returns
            AIMessage: The review chain's answer.
        """
        # Tag every LLM request with the user so LiteLLM attributes usage to them
        context_chain = self.context_prompt | self.trimmer | self.llm_with_tools.bind(user=user_id)
        review_chain = self.review_prompt | self.llm.bind(user=user_id)

        ai_with_tools = await context_chain.ainvoke(
            {"user_input": user_input, "conversation": conversation},
            config={"run_name": "context", "callbacks": callbacks},
        )
        await generate_context(ai_with_tools, conversation, config={"callbacks": callbacks})

        return await review_chain.ainvoke(
            {"user_id": user_id, "user_input": user_input, "conversation": conversation},
            config={"run_name": "final-response", "callbacks": callbacks},
        )

    async def answer(self, user_input: str, user_id: str, session_id: str) -> TurnResult:
        """
        Handle one conversation turn from question to saved answer.

        :param
            user_input (str): The user's question.
            user_id (str): ID of the user asking.
            session_id (str): ID of the chat session (Redis history key).

        :returns
            TurnResult: The answer, or the guardrail refusal if blocked.
        """
        history = create_chat_history(session_id)
        conversation = list(await history.aget_messages())
        user_message = HumanMessage(user_input)
        conversation.append(user_message)

        # A new handler per request keeps concurrent requests' traces apart
        langfuse_handler = CallbackHandler()

        # One parent span per question groups the rail check and all chains
        with self.langfuse.start_as_current_observation(
            as_type="span", name="user-query", input=user_input
        ) as span:
            with propagate_attributes(session_id=session_id, user_id=user_id):
                check = await self.check_input(user_input)
                if check.blocked:
                    # Blocked questions skip the chains and are not saved to Redis
                    span.update(output=check.message, metadata={"triggered_input_rail": check.triggered_rail})
                    return TurnResult(response=check.message, blocked=True)

                response = await self.generate_response(conversation, user_input, user_id, [langfuse_handler])
            span.update(output=response.content)

        # Save only the clean question and final answer; tool calls and
        # intermediate messages stay out of the stored history
        await history.aadd_messages([user_message, response])
        return TurnResult(response=response.content)
