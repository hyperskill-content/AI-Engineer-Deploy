"""
Request and response schemas for the smartphone assistant API.

FastAPI uses these Pydantic models to validate the JSON body of incoming
requests and to serialize (and document) the JSON it sends back.
"""
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """
    Body of a POST /ask request, sent by the main web application.

    Attributes:
        user_input (str): The question the user typed into the frontend form.
        user_id (str): ID of the signed-in user. Used to personalize the
            answer, to group traces in Langfuse and to attribute LLM usage
            to the user in LiteLLM.
        session_id (str): ID of the user's chat session. Used as the key for
            the chat history stored in Redis and to group traces in Langfuse.
    """
    user_input: str
    user_id: str
    session_id: str


class QueryResponse(BaseModel):
    """
    Body of the response returned by POST /ask.

    Attributes:
        response (str): Text to display to the user in the frontend.
        blocked (bool): True when the input guardrail rejected the question,
            in which case `response` is the guardrail's refusal message.
        user_id (str): Echo of the request's user ID.
        session_id (str): Echo of the request's session ID.
    """
    response: str
    blocked: bool = Field(default=False)
    user_id: str
    session_id: str
