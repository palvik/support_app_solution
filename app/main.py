"""HTTP adapter around SupportService.

FastAPI's job here is narrow: route requests, validate input against the schemas,
serialize responses, publish the OpenAPI contract and map application errors to HTTP.
Nothing in this file knows about LangGraph.

Run from this folder:  python -m uvicorn app.main:app --reload
Then open:             http://127.0.0.1:8000/docs
"""

from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .errors import (
    ApprovalPendingError,
    ConfigurationError,
    InvalidDecisionsError,
    NoPendingApprovalError,
    ProviderUnavailableError,
    SupportError,
    ThreadNotFoundError,
)
from .schemas import AgentResponse, ChatRequest, DecisionRequest, ErrorDetail, ErrorResponse
from .service import SupportService
from .settings import get_settings

# --- The service dependency ----------------------------------------------------------------


# One service per server process: it owns the in-memory checkpointer, so every request must share it.
# Python runs this line once, on the module's first import, before the server accepts any request.
support_service = SupportService()


def get_support_service() -> SupportService:
    """Give every request the one service. FastAPI resolves this dependency even when the request
    body turns out to be invalid; that costs nothing, because the service builds its agent on first
    use. Tests replace it through app.dependency_overrides.
    """
    return support_service


SupportServiceDep = Annotated[SupportService, Depends(get_support_service)]

# --- Routes: thin; they delegate every decision to the service -----------------------------

router = APIRouter()
ERROR_RESPONSES = {code: {'model': ErrorResponse} for code in (404, 409, 422, 500, 503)}


@router.get('/health')
def health() -> dict[str, str]:
    """Liveness only: the process answers. It does not check the model provider."""
    return {'status': 'ok'}


# Plain `def`, not `async def`: agent.invoke blocks, so FastAPI runs these in a worker thread.
@router.post('/chat', responses=ERROR_RESPONSES)
def chat(body: ChatRequest, service: SupportServiceDep) -> AgentResponse:
    return service.chat(body)


@router.post('/threads/{thread_id}/decisions', responses=ERROR_RESPONSES)
def decide(thread_id: str, body: DecisionRequest, service: SupportServiceDep) -> AgentResponse:
    return service.decide(thread_id, body)


@router.get('/threads/{thread_id}', responses=ERROR_RESPONSES)
def thread_state(thread_id: str, service: SupportServiceDep) -> AgentResponse:
    return service.state(thread_id)


# --- Application errors -> HTTP: one table decides ------------------------------------------

ERROR_STATUS: dict[type[SupportError], tuple[int, str, str]] = {
    ThreadNotFoundError: (404, 'thread_not_found',
                          'This conversation does not exist. Omit thread_id to start a new one.'),
    ApprovalPendingError: (409, 'approval_pending',
                           'This conversation is waiting for a decision on a proposed action.'),
    NoPendingApprovalError: (409, 'no_pending_approval',
                             'This conversation has no action waiting for a decision.'),
    InvalidDecisionsError: (409, 'invalid_decisions',
                            'Send one allowed decision per pending action, in the returned order.'),
    ConfigurationError: (503, 'configuration_error',
                         'The model configuration is missing or was rejected. Run check_setup.py.'),
    ProviderUnavailableError: (503, 'provider_unavailable',
                               'The model provider could not serve this request. Try again later.'),
}


def error_response(status: int, error: str, message: str,
                   details: list[ErrorDetail] | None = None) -> JSONResponse:
    body = ErrorResponse(error=error, message=message, details=details)
    return JSONResponse(status_code=status, content=body.model_dump(exclude_none=True))


def register_error_handlers(app: FastAPI) -> None:
    # The handlers are `async def` safely: they only build a response, with no blocking I/O.
    @app.exception_handler(SupportError)
    async def application_error(request: Request, exc: SupportError) -> JSONResponse:
        status, error, message = ERROR_STATUS.get(
            type(exc), (500, 'internal_error', 'Something went wrong on our side.'))
        return error_response(status, error, message)  # never the exception's own text

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Report where and why, but never echo the submitted values back.
        details = [ErrorDetail(location=list(e['loc']), message=e['msg'], type=e['type'])
                   for e in exc.errors()]
        return error_response(422, 'invalid_request', 'The request does not match the API contract.', details)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        # FastAPI's own errors, raised before any route runs: an unknown path (404), a wrong method (405).
        phrase = HTTPStatus(exc.status_code).phrase  # 'Not Found', 'Method Not Allowed'
        response = error_response(exc.status_code, phrase.lower().replace(' ', '_'), f'{phrase}.')
        response.headers.update(exc.headers or {})  # keep headers such as Allow on a 405
        return response

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        # The client gets no internals. For this unexpected case, the traceback still reaches the server log.
        return error_response(500, 'internal_error', 'Something went wrong on our side.')


# --- The application -------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Build a fresh application. Tests and the optional variants call this too."""
    app = FastAPI(title=get_settings().app_name, version='1.0')
    register_error_handlers(app)
    app.include_router(router)
    return app


app = create_app()
