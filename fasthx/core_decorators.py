import inspect
from collections.abc import Callable, Coroutine
from functools import wraps
from typing import Literal, Protocol, cast, overload

from fastapi import HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.utils import is_body_allowed_for_status_code

from .dependencies import DependsHXRequest, DependsPageRequest, DependsResponse
from .typing import (
    AsyncRenderFunction,
    MaybeAsyncFunc,
    P,
    RenderFunction,
    StreamingRenderFunction,
    SyncRenderFunction,
    T,
    Tcontra,
)
from .utils import add_vary_header, append_to_signature, execute_maybe_sync_func, get_used_headers


def _get_status_code(request: Request, response: Response, *, is_error: bool) -> int:
    """
    Returns the status code to use for the rendered response.

    Arguments:
        request: The current request.
        response: The FastAPI `Response` dependency the route and its dependencies can change.
        is_error: Whether an error is being rendered. The status code in the route's decorator
            is the one for success, so it doesn't apply to errors.
    """
    # The default status code of the FastAPI Response dependency is None
    # (not allowed by the typing but required for FastAPI).
    if response.status_code:
        return response.status_code

    route_status_code: int | None = getattr(request.scope.get("route"), "status_code", None)
    # Rendered responses always have a body, so 204 for example can not be used.
    if is_error or route_status_code is None or not is_body_allowed_for_status_code(route_status_code):
        return status.HTTP_200_OK

    return route_status_code


# -- Rendering decorators


class HXReturnType(Protocol[T]):
    def __call__(
        self, func: MaybeAsyncFunc[P, T | Response], /
    ) -> Callable[P, Coroutine[None, None, T | Response]]: ...


@overload
def hx(
    render: StreamingRenderFunction[T],
    *,
    no_data: bool = False,
    render_error: StreamingRenderFunction[Exception] | None = None,
    stream: Literal[True],
) -> HXReturnType[T]: ...


@overload
def hx(
    render: SyncRenderFunction[T],
    *,
    no_data: bool = False,
    render_error: RenderFunction[Exception] | None = None,
    stream: Literal[False] = False,
) -> HXReturnType[T]: ...


@overload
def hx(
    render: AsyncRenderFunction[T],
    *,
    no_data: bool = False,
    render_error: RenderFunction[Exception] | None = None,
    stream: Literal[False] = False,
) -> HXReturnType[T]: ...


def hx(
    render: RenderFunction[T] | StreamingRenderFunction[T],
    *,
    no_data: bool = False,
    render_error: RenderFunction[Exception] | StreamingRenderFunction[Exception] | None = None,
    stream: bool = False,
) -> HXReturnType[T]:
    """
    Decorator that converts a FastAPI route's return value into HTML if the request was
    an HTMX one.

    Arguments:
        render: The render function converting the route's return value to HTML.
        no_data: If set, the route will only accept HTMX requests.
        render_error: Optional render function for handling exceptions raised by the decorated route.
            If not `None`, it is expected to raise an error if the exception can not be rendered.
        stream: If set, the route will stream the response. `render` (and `render_error` if not `None`)
            must be a `StreamingRenderFunction` in that case.

    Returns:
        The rendered HTML for HTMX requests, otherwise the route's unchanged return value.
    """

    def decorator(
        func: MaybeAsyncFunc[P, T | Response],
    ) -> Callable[P, Coroutine[None, None, T | Response]]:
        @wraps(func)
        async def wrapper(
            __hx_request: DependsHXRequest,
            __hx_response: DependsResponse,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> T | Response:
            if no_data and __hx_request is None:
                raise HTTPException(
                    status.HTTP_400_BAD_REQUEST, "This route can only process HTMX requests."
                )

            try:
                result = await execute_maybe_sync_func(func, *args, **kwargs)
                renderer = render
            except Exception as e:
                # Reraise if not HX request, because the checks later don't differentiate between
                # error and non-error result objects.
                if render_error is None or __hx_request is None:
                    raise e

                result = e  # type: ignore[assignment]
                renderer = render_error  # type: ignore[assignment]

            if isinstance(result, Response):
                return result

            # The same URL returns data or HTML depending on this header. Without `Vary`,
            # a cache or the browser's back button may show one in place of the other.
            add_vary_header(__hx_response, "HX-Request")

            if __hx_request is None:
                return result

            status_code = _get_status_code(
                __hx_request, __hx_response, is_error=isinstance(result, Exception)
            )

            if stream:
                renderer = cast(StreamingRenderFunction[T | Exception], renderer)
                content_stream = renderer(result, context=kwargs, request=__hx_request)
                add_vary_header(__hx_response, *get_used_headers(__hx_request))

                return StreamingResponse(
                    content_stream,
                    status_code=status_code,
                    headers=__hx_response.headers,
                    media_type="text/html",
                    background=__hx_response.background,
                )
            else:
                renderer = cast(RenderFunction[T | Exception], renderer)
                rendered: str = await execute_maybe_sync_func(
                    renderer, result, context=kwargs, request=__hx_request
                )
                add_vary_header(__hx_response, *get_used_headers(__hx_request))

                return HTMLResponse(
                    rendered,
                    status_code=status_code,
                    headers=__hx_response.headers,
                    background=__hx_response.background,
                )

        return append_to_signature(
            wrapper,  # type: ignore[arg-type]
            inspect.Parameter(
                "__hx_request",
                inspect.Parameter.KEYWORD_ONLY,
                annotation=DependsHXRequest,
            ),
            inspect.Parameter(
                "__hx_response",
                inspect.Parameter.KEYWORD_ONLY,
                annotation=DependsResponse,
            ),
        )

    return decorator


class PageReturnType(Protocol[Tcontra]):
    def __call__(
        self, func: MaybeAsyncFunc[P, Tcontra | Response], /
    ) -> Callable[P, Coroutine[None, None, Response]]: ...


@overload
def page(
    render: StreamingRenderFunction[T],
    *,
    render_error: StreamingRenderFunction[Exception] | None = None,
    stream: Literal[True],
) -> PageReturnType[T]: ...


@overload
def page(
    render: SyncRenderFunction[T],
    *,
    render_error: RenderFunction[Exception] | None = None,
    stream: Literal[False] = False,
) -> PageReturnType[T]: ...


@overload
def page(
    render: AsyncRenderFunction[T],
    *,
    render_error: RenderFunction[Exception] | None = None,
    stream: Literal[False] = False,
) -> PageReturnType[T]: ...


def page(
    render: RenderFunction[T] | StreamingRenderFunction[T],
    *,
    render_error: RenderFunction[Exception] | StreamingRenderFunction[Exception] | None = None,
    stream: bool = False,
) -> PageReturnType[T]:
    """
    Decorator that converts a FastAPI route's return value into HTML.

    Arguments:
        render: The render function converting the route's return value to HTML.
        render_error: Optional render function for handling exceptions raised by the decorated route.
            If not `None`, it is expected to raise an error if the exception can not be rendered.
        stream: If set, the route will stream the response. `render` (and `render_error` if not `None`)
            must be a `StreamingRenderFunction` in that case.
    """

    def decorator(func: MaybeAsyncFunc[P, T | Response]) -> Callable[P, Coroutine[None, None, Response]]:
        @wraps(func)
        async def wrapper(
            __page_request: DependsPageRequest,
            __page_response: DependsResponse,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> Response:
            try:
                result = await execute_maybe_sync_func(func, *args, **kwargs)
                renderer = render
            except Exception as e:
                if render_error is None:
                    raise e

                result = e  # type: ignore[assignment]
                renderer = render_error  # type: ignore[assignment]

            if isinstance(result, Response):
                return result

            status_code = _get_status_code(
                __page_request, __page_response, is_error=isinstance(result, Exception)
            )

            if stream:
                renderer = cast(StreamingRenderFunction[T | Exception], renderer)
                content_stream = renderer(result, context=kwargs, request=__page_request)
                add_vary_header(__page_response, *get_used_headers(__page_request))

                return StreamingResponse(
                    content_stream,
                    status_code=status_code,
                    headers=__page_response.headers,
                    media_type="text/html",
                    background=__page_response.background,
                )
            else:
                renderer = cast(RenderFunction[T | Exception], renderer)
                rendered = await execute_maybe_sync_func(
                    renderer, result, context=kwargs, request=__page_request
                )
                add_vary_header(__page_response, *get_used_headers(__page_request))

                return HTMLResponse(
                    rendered,
                    status_code=status_code,
                    headers=__page_response.headers,
                    background=__page_response.background,
                )

        return append_to_signature(
            wrapper,  # type: ignore[arg-type]
            inspect.Parameter(
                "__page_request",
                inspect.Parameter.KEYWORD_ONLY,
                annotation=DependsPageRequest,
            ),
            inspect.Parameter(
                "__page_response",
                inspect.Parameter.KEYWORD_ONLY,
                annotation=DependsResponse,
            ),
            # Override the return annotation to Response to prevent FastAPI from
            # trying to resolve the return type, it will be converted to a Response
            # object anyway.
            return_annotation=Response,
        )

    return decorator
