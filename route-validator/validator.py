"""Core validation logic — independent of the HTTP layer."""

from models import (
    RouteSegment,
    RouteStatus,
    RouteValidationRequest,
    RouteValidationResponse,
    Vehicle,
)
from rules import NOT_PERMITTED_RULES, WARNING_RULES


def validate_route(request: RouteValidationRequest) -> RouteValidationResponse:
    """
    Apply all rules to the requested route and return a classification.

    Classification priority (highest first):
      1. not_permitted  — any NOT_PERMITTED_RULE fires
      2. warning        — any WARNING_RULE fires
      3. valid          — no rule fires
    """
    segments: list[RouteSegment] = request.segments
    vehicle: Vehicle = request.vehicle

    triggered_not_permitted: list[str] = []
    explanations_not_permitted: list[str] = []

    for rule_fn in NOT_PERMITTED_RULES:
        result = rule_fn(segments, vehicle)
        if result.triggered:
            triggered_not_permitted.append(result.rule_id)
            explanations_not_permitted.append(result.explanation)

    if triggered_not_permitted:
        return RouteValidationResponse(
            route_id=request.route_id,
            status=RouteStatus.NOT_PERMITTED,
            explanation=" ".join(explanations_not_permitted),
            violated_rules=triggered_not_permitted,
        )

    triggered_warnings: list[str] = []
    explanations_warnings: list[str] = []

    for rule_fn in WARNING_RULES:
        result = rule_fn(segments, vehicle)
        if result.triggered:
            triggered_warnings.append(result.rule_id)
            explanations_warnings.append(result.explanation)

    if triggered_warnings:
        return RouteValidationResponse(
            route_id=request.route_id,
            status=RouteStatus.WARNING,
            explanation=" ".join(explanations_warnings),
            violated_rules=triggered_warnings,
        )

    return RouteValidationResponse(
        route_id=request.route_id,
        status=RouteStatus.VALID,
        explanation=None,
        violated_rules=[],
    )
