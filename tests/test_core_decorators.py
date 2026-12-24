from __future__ import annotations  # Tests https://github.com/volfpeter/fasthx/issues/68

from collections.abc import AsyncIterator
from typing import Any, Literal, cast

import pytest
from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.testclient import TestClient

from fasthx import ComponentHeader, hx, page
from fasthx.typing import SyncRenderFunction

from .data import DependsRandomNumber, User, user_list_html, user_list_json, users


def render_user_list(result: list[User], *, context: dict[str, Any], request: Request) -> str:
    # Test that the value of the DependsRandomNumber dependency is in the context.
    random_number = context["random_number"]
    assert random_number == 4

    return "".join(("<ul>", *(f"<li>{u.name} (active={u.active})</li>" for u in result), "</ul>"))


async def async_render_user_list(result: list[User], *, context: dict[str, Any], request: Request) -> str:
    return render_user_list(result, context=context, request=request)


class DataError(Exception):
    def __init__(self, message: str, response: Response) -> None:
        self.message = message
        # Highlight how to set the response code for a route that has error rendering.
        response.status_code = 499


def render_data_error(result: Exception, *, context: dict[str, Any], request: Request) -> str:
    if isinstance(result, DataError):
        return f'<DataError message="{result.message}" />'

    raise result


def set_test_header(response: Response) -> None:
    response.headers["test-header"] = "exists"


@pytest.fixture
def hx_app() -> FastAPI:  # noqa: C901
    app = FastAPI()

    @app.get("/")
    @page(render_user_list)
    def index(
        request: Request,  # Tests that it doesn't conflict with the decorator's Request dependency.
        random_number: DependsRandomNumber,
    ) -> list[User]:
        return users

    @app.get("/htmx-or-data")
    @hx(render_user_list)
    def htmx_or_data(
        request: Request,  # Tests that it doesn't conflict with the decorator's Request dependency.
        random_number: DependsRandomNumber,
        response: Response,
    ) -> list[User]:
        response.headers["test-header"] = "exists"
        return users

    @app.get("/htmx-only")
    @hx(async_render_user_list, no_data=True)
    async def htmx_only(random_number: DependsRandomNumber) -> list[User]:
        return users

    @app.get("/dependency-header-hx", dependencies=[Depends(set_test_header)])
    @hx(render_user_list)
    def dependency_header_hx(random_number: DependsRandomNumber) -> list[User]:
        return users

    @app.get("/dependency-header-page", dependencies=[Depends(set_test_header)])
    @page(render_user_list)
    def dependency_header_page(random_number: DependsRandomNumber) -> list[User]:
        return users

    @app.get("/error/{kind}")
    @hx(render_user_list, render_error=render_data_error)
    def error_in_route(kind: str, response: Response) -> list[User]:
        if kind == "data":
            raise DataError("test-message", response)
        elif kind == "value":
            raise ValueError("Value error was requested.")

        return users

    @app.get("/error-no-data/{kind}")
    @hx(render_user_list, render_error=render_data_error, no_data=True)
    def error_in_route_no_data(kind: str, response: Response) -> list[User]:
        if kind == "data":
            raise DataError("test-message", response)
        elif kind == "value":
            raise ValueError("Value error was requested.")

        return users

    @app.get("/error-page/{kind}")
    @page(render_user_list, render_error=render_data_error)
    def error_in_route_page(kind: str, response: Response) -> list[User]:
        if kind == "data":
            raise DataError("test-message", response)
        elif kind == "value":
            raise ValueError("Value error was requested.")

        return users

    return app


@pytest.fixture
def hx_client(hx_app: FastAPI) -> TestClient:
    return TestClient(hx_app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("route", "headers", "status", "expected", "response_headers"),
    (
        # page() - always renders the HTML result.
        ("/", {"HX-Request": "true"}, 200, user_list_html, {}),
        ("/", None, 200, user_list_html, {}),
        ("/", {"HX-Request": "false"}, 200, user_list_html, {}),
        # hx() - returns JSON for non-HTMX requests.
        ("/htmx-or-data", {"HX-Request": "true"}, 200, user_list_html, {"test-header": "exists"}),
        ("/htmx-or-data", None, 200, user_list_json, {"test-header": "exists"}),
        ("/htmx-or-data", {"HX-Request": "false"}, 200, user_list_json, {"test-header": "exists"}),
        # hy(no_data=True) - raises exception for non-HTMX requests.
        ("/htmx-only", {"HX-Request": "true"}, 200, user_list_html, {}),
        ("/htmx-only", None, 400, "", {}),
        ("/htmx-only", {"HX-Request": "false"}, 400, "", {}),
    ),
)
def test_hx_and_page(
    hx_client: TestClient,
    route: str,
    headers: dict[str, str] | None,
    status: int,
    expected: str,
    response_headers: dict[str, str],
) -> None:
    response = hx_client.get(route, headers=headers)
    assert response.status_code == status
    if status == 400:
        return

    result = response.text
    assert result == expected

    assert all((response.headers.get(key) == value) for key, value in response_headers.items())


@pytest.mark.parametrize("route", ("/dependency-header-hx", "/dependency-header-page"))
def test_hx_and_page_keep_dependency_response_headers(hx_client: TestClient, route: str) -> None:
    response = hx_client.get(route, headers={"HX-Request": "true"})
    assert response.status_code == 200
    assert response.text == user_list_html
    assert response.headers.get("test-header") == "exists"


@pytest.mark.parametrize(
    ("route", "headers", "status", "expected"),
    (
        ("/error/data", {"HX-Request": "true"}, 499, '<DataError message="test-message" />'),
        ("/error/data", None, 500, None),  # No rendering, internal server error
        ("/error/value", {"HX-Request": "true"}, 500, None),  # No rendering for value route
        ("/error-no-data/data", {"HX-Request": "true"}, 499, '<DataError message="test-message" />'),
        ("/error-no-data/data", None, 400, None),  # No data, bad request
        ("/error-no-data/value", {"HX-Request": "true"}, 500, None),  # No rendering for value route
        ("/error-page/data", {"HX-Request": "true"}, 499, '<DataError message="test-message" />'),
        ("/error-page/data", None, 499, '<DataError message="test-message" />'),  # Rendering non-HX request
        ("/error-page/value", {"HX-Request": "true"}, 500, None),  # No rendering for value route
    ),
)
def test_hx_and_page_error_rendering(
    hx_client: TestClient,
    route: str,
    headers: dict[str, str] | None,
    status: int,
    expected: str | None,
) -> None:
    response = hx_client.get(route, headers=headers)
    assert response.status_code == status
    if expected is not None:
        assert response.text == expected


def render_text(result: Any, *, context: dict[str, Any], request: Request) -> str:
    return str(result)


async def stream_text(result: Any, *, context: dict[str, Any], request: Request) -> AsyncIterator[str]:
    yield str(result)


@pytest.mark.parametrize("stream", (True, False))
@pytest.mark.parametrize("use_router", (True, False))
def test_status_code_of_route_is_kept(stream: bool, use_router: bool) -> None:
    app = FastAPI()
    router = APIRouter() if use_router else app.router
    # The overloads need to know the value of stream, so pick one of them for the type checker.
    render = cast(SyncRenderFunction[Any], stream_text if stream else render_text)
    no_stream = cast(Literal[False], stream)

    @router.post("/hx", status_code=201)
    @hx(render, stream=no_stream)
    def hx_route() -> str:
        return "created"

    @router.post("/page", status_code=201)
    @page(render, stream=no_stream)
    def page_route() -> str:
        return "created"

    @router.post("/changed", status_code=201)
    @page(render, stream=no_stream)
    def changed(response: Response) -> str:
        response.status_code = 202
        return "accepted"

    @router.post("/error", status_code=201)
    @page(render, render_error=render, stream=no_stream)
    def error() -> str:
        raise ValueError("failed")

    @router.post("/no-body", status_code=204)
    @page(render, stream=no_stream)
    def no_body() -> None: ...

    if use_router:
        app.include_router(router, prefix="/sub")

    client = TestClient(app, headers={"HX-Request": "true"})
    prefix = "/sub" if use_router else ""
    responses = {
        path: client.post(prefix + path) for path in ("/hx", "/page", "/changed", "/error", "/no-body")
    }
    assert {path: (r.status_code, r.text) for path, r in responses.items()} == {
        "/hx": (201, "created"),
        "/page": (201, "created"),
        "/changed": (202, "accepted"),
        "/error": (200, "failed"),
        "/no-body": (200, "None"),
    }


def test_vary_header() -> None:
    app = FastAPI()
    selector = ComponentHeader("X-Component", {"text": render_text}, default=render_text)

    def render_selected(result: Any, *, context: dict[str, Any], request: Request) -> str:
        return selector.get_component(request, None)(result, context=context, request=request)

    @app.get("/data")
    @hx(render_text)
    def data() -> str:
        return "data"

    @app.get("/own-header")
    @hx(render_text)
    def own_header(response: Response) -> str:
        response.headers["Vary"] = "Accept, hx-request"
        return "data"

    @app.get("/selected")
    @hx(render_selected)
    def selected() -> str:
        return "data"

    @app.get("/page")
    @page(render_text)
    def simple_page() -> str:
        return "data"

    @app.get("/selected-page")
    @page(render_selected)
    def selected_page() -> str:
        return "data"

    def get_vary(path: str, *, htmx: bool) -> str | None:
        response = client.get(path, headers={"HX-Request": "true"} if htmx else None)
        assert response.status_code == 200
        vary: str | None = response.headers.get("vary")
        return vary

    client = TestClient(app)
    assert get_vary("/data", htmx=True) == "HX-Request"
    assert get_vary("/data", htmx=False) == "HX-Request"
    assert get_vary("/own-header", htmx=True) == "Accept, hx-request"
    assert get_vary("/own-header", htmx=False) == "Accept, hx-request"
    assert get_vary("/selected", htmx=True) == "HX-Request, X-Component"
    assert get_vary("/page", htmx=True) is None
    assert get_vary("/selected-page", htmx=False) == "X-Component"
