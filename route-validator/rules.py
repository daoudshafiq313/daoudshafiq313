"""
Rule-based route validation engine.

Each rule is a pure function:
    check(segments, vehicle) -> (triggered: bool, explanation: str)

Rules that constitute hard violations belong in NOT_PERMITTED_RULES.
Rules that warrant a caution belong in WARNING_RULES.

Evaluation order: NOT_PERMITTED_RULES are checked first.  If any fires the
route is immediately classified as not_permitted.  Then WARNING_RULES are
checked; if any fires the route is classified as warning.  Only when no rule
fires is the route classified as valid.

This design keeps results consistent and reproducible: the same input always
produces the same output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from models import RouteSegment, Vehicle


@dataclass(frozen=True)
class RuleResult:
    rule_id: str
    triggered: bool
    explanation: str


RuleFn = Callable[[list[RouteSegment], Vehicle], RuleResult]


# ---------------------------------------------------------------------------
# NOT-PERMITTED rules
# ---------------------------------------------------------------------------


def rule_hazmat_restricted(segments: list[RouteSegment], vehicle: Vehicle) -> RuleResult:
    """Vehicle carries hazmat but at least one segment prohibits it."""
    rule_id = "HAZMAT_RESTRICTED"
    if not vehicle.carries_hazmat:
        return RuleResult(rule_id, False, "")
    offenders = [s.from_node + "→" + s.to_node for s in segments if s.hazmat_restricted]
    if offenders:
        return RuleResult(
            rule_id,
            True,
            f"Hazardous-material transport is not permitted on segment(s): {', '.join(offenders)}.",
        )
    return RuleResult(rule_id, False, "")


def rule_weight_limit_exceeded(segments: list[RouteSegment], vehicle: Vehicle) -> RuleResult:
    """Vehicle exceeds the weight limit on at least one segment."""
    rule_id = "WEIGHT_LIMIT_EXCEEDED"
    offenders = []
    for s in segments:
        if s.weight_limit_t is not None and vehicle.weight_t > s.weight_limit_t:
            offenders.append(
                f"{s.from_node}→{s.to_node} (limit {s.weight_limit_t} t, vehicle {vehicle.weight_t} t)"
            )
    if offenders:
        return RuleResult(
            rule_id,
            True,
            f"Vehicle weight exceeds the limit on segment(s): {', '.join(offenders)}.",
        )
    return RuleResult(rule_id, False, "")


def rule_permit_required_missing(segments: list[RouteSegment], vehicle: Vehicle) -> RuleResult:
    """Route uses a segment that requires a special permit but vehicle has none."""
    rule_id = "PERMIT_REQUIRED_MISSING"
    if vehicle.has_special_permit:
        return RuleResult(rule_id, False, "")
    offenders = [s.from_node + "→" + s.to_node for s in segments if s.permit_required]
    if offenders:
        return RuleResult(
            rule_id,
            True,
            f"A special permit is required for segment(s): {', '.join(offenders)}. "
            "The vehicle does not hold a valid permit.",
        )
    return RuleResult(rule_id, False, "")


# ---------------------------------------------------------------------------
# WARNING rules
# ---------------------------------------------------------------------------


def rule_time_restricted_segment(segments: list[RouteSegment], vehicle: Vehicle) -> RuleResult:
    """Route passes through at least one time-restricted segment."""
    rule_id = "TIME_RESTRICTED_SEGMENT"
    offenders = [s.from_node + "→" + s.to_node for s in segments if s.time_restricted]
    if offenders:
        return RuleResult(
            rule_id,
            True,
            f"The following segment(s) have time-of-day restrictions that may affect travel: "
            f"{', '.join(offenders)}. Verify that the planned departure time complies.",
        )
    return RuleResult(rule_id, False, "")


def rule_non_recommended_road_class(segments: list[RouteSegment], vehicle: Vehicle) -> RuleResult:
    """Trucks routed over residential roads — operationally discouraged."""
    rule_id = "NON_RECOMMENDED_ROAD_CLASS"
    if vehicle.type != "truck":
        return RuleResult(rule_id, False, "")
    offenders = [
        s.from_node + "→" + s.to_node
        for s in segments
        if s.road_class in ("residential", "unclassified", "track")
    ]
    if offenders:
        return RuleResult(
            rule_id,
            True,
            f"Truck routing over residential/unclassified roads is not recommended. "
            f"Affected segment(s): {', '.join(offenders)}.",
        )
    return RuleResult(rule_id, False, "")


def rule_excessive_total_length(segments: list[RouteSegment], vehicle: Vehicle) -> RuleResult:
    """Total route length exceeds a threshold that typically requires a rest-stop plan."""
    rule_id = "EXCESSIVE_TOTAL_LENGTH"
    total_km = sum(s.length_km for s in segments)
    threshold_km = 900.0
    if total_km > threshold_km:
        return RuleResult(
            rule_id,
            True,
            f"Total route length is {total_km:.1f} km, which exceeds {threshold_km:.0f} km. "
            "Ensure rest-stop planning and driver hours compliance.",
        )
    return RuleResult(rule_id, False, "")


# ---------------------------------------------------------------------------
# Rule registries (evaluation order matters within each list)
# ---------------------------------------------------------------------------

NOT_PERMITTED_RULES: list[RuleFn] = [
    rule_hazmat_restricted,
    rule_weight_limit_exceeded,
    rule_permit_required_missing,
]

WARNING_RULES: list[RuleFn] = [
    rule_time_restricted_segment,
    rule_non_recommended_road_class,
    rule_excessive_total_length,
]
