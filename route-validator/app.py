"""FastAPI application exposing the route validation backend."""

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from models import RouteValidationRequest, RouteValidationResponse
from validator import validate_route

app = FastAPI(
    title="Route Validator",
    description=(
        "Decision-support backend for planners. "
        "Classifies a manually selected route as valid, warning, or not_permitted "
        "using consistent, rule-based logic. The planner retains full authority "
        "over the final selection."
    ),
    version="1.0.0",
)


@app.post(
    "/validate-route",
    response_model=RouteValidationResponse,
    summary="Validate a planner-selected route",
    response_description=(
        "Classification of the route: valid, warning, or not_permitted, "
        "with an explanation for the latter two cases."
    ),
)
def validate_route_endpoint(request: RouteValidationRequest) -> RouteValidationResponse:
    """
    Validate the manually selected route submitted by the planner.

    - **valid** – no rule violations detected.
    - **warning** – the route is allowed but one or more advisory conditions apply.
      The planner should review the explanation before confirming.
    - **not_permitted** – the route violates one or more hard constraints and
      cannot be used as submitted.  The explanation describes which constraints
      were violated.
    """
    return validate_route(request)


@app.get("/health", include_in_schema=False)
def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})
