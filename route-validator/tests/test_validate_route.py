"""
Tests for the POST /validate-route backend.

Each test exercises a single rule or a combination to verify that:
- the correct status is returned
- explanations are present for warning and not_permitted
- valid routes produce no explanation
- results are deterministic (same input → same output)
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from fastapi.testclient import TestClient

from app import app
from models import RouteStatus

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BASE_SEGMENT = {
    "from_node": "A",
    "to_node": "B",
    "road_class": "primary",
    "length_km": 50.0,
    "hazmat_restricted": False,
    "permit_required": False,
    "weight_limit_t": None,
    "time_restricted": False,
}

BASE_VEHICLE = {
    "type": "truck",
    "weight_t": 10.0,
    "carries_hazmat": False,
    "has_special_permit": False,
}


def make_payload(**overrides):
    payload = {
        "route_id": "test-route",
        "segments": [BASE_SEGMENT.copy()],
        "vehicle": BASE_VEHICLE.copy(),
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_valid_route():
    resp = client.post("/validate-route", json=make_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == RouteStatus.VALID
    assert body["explanation"] is None
    assert body["violated_rules"] == []


def test_valid_route_is_deterministic():
    payload = make_payload()
    r1 = client.post("/validate-route", json=payload).json()
    r2 = client.post("/validate-route", json=payload).json()
    assert r1 == r2


# ---------------------------------------------------------------------------
# NOT-PERMITTED rules
# ---------------------------------------------------------------------------


def test_hazmat_restricted_not_permitted():
    segment = {**BASE_SEGMENT, "hazmat_restricted": True}
    vehicle = {**BASE_VEHICLE, "carries_hazmat": True}
    resp = client.post("/validate-route", json=make_payload(segments=[segment], vehicle=vehicle))
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == RouteStatus.NOT_PERMITTED
    assert "HAZMAT_RESTRICTED" in body["violated_rules"]
    assert body["explanation"]


def test_hazmat_ok_if_segment_not_restricted():
    vehicle = {**BASE_VEHICLE, "carries_hazmat": True}
    resp = client.post("/validate-route", json=make_payload(vehicle=vehicle))
    assert resp.json()["status"] == RouteStatus.VALID


def test_weight_limit_exceeded_not_permitted():
    segment = {**BASE_SEGMENT, "weight_limit_t": 5.0}
    vehicle = {**BASE_VEHICLE, "weight_t": 10.0}
    resp = client.post("/validate-route", json=make_payload(segments=[segment], vehicle=vehicle))
    body = resp.json()
    assert body["status"] == RouteStatus.NOT_PERMITTED
    assert "WEIGHT_LIMIT_EXCEEDED" in body["violated_rules"]
    assert body["explanation"]


def test_weight_exactly_at_limit_is_valid():
    segment = {**BASE_SEGMENT, "weight_limit_t": 10.0}
    vehicle = {**BASE_VEHICLE, "weight_t": 10.0}
    resp = client.post("/validate-route", json=make_payload(segments=[segment], vehicle=vehicle))
    assert resp.json()["status"] == RouteStatus.VALID


def test_permit_required_missing_not_permitted():
    segment = {**BASE_SEGMENT, "permit_required": True}
    resp = client.post("/validate-route", json=make_payload(segments=[segment]))
    body = resp.json()
    assert body["status"] == RouteStatus.NOT_PERMITTED
    assert "PERMIT_REQUIRED_MISSING" in body["violated_rules"]
    assert body["explanation"]


def test_permit_required_with_permit_is_valid():
    segment = {**BASE_SEGMENT, "permit_required": True}
    vehicle = {**BASE_VEHICLE, "has_special_permit": True}
    resp = client.post("/validate-route", json=make_payload(segments=[segment], vehicle=vehicle))
    assert resp.json()["status"] == RouteStatus.VALID


# ---------------------------------------------------------------------------
# WARNING rules
# ---------------------------------------------------------------------------


def test_time_restricted_segment_warning():
    segment = {**BASE_SEGMENT, "time_restricted": True}
    resp = client.post("/validate-route", json=make_payload(segments=[segment]))
    body = resp.json()
    assert body["status"] == RouteStatus.WARNING
    assert "TIME_RESTRICTED_SEGMENT" in body["violated_rules"]
    assert body["explanation"]


def test_non_recommended_road_class_warning():
    segment = {**BASE_SEGMENT, "road_class": "residential"}
    resp = client.post("/validate-route", json=make_payload(segments=[segment]))
    body = resp.json()
    assert body["status"] == RouteStatus.WARNING
    assert "NON_RECOMMENDED_ROAD_CLASS" in body["violated_rules"]
    assert body["explanation"]


def test_non_recommended_road_class_ignored_for_car():
    segment = {**BASE_SEGMENT, "road_class": "residential"}
    vehicle = {**BASE_VEHICLE, "type": "car"}
    resp = client.post("/validate-route", json=make_payload(segments=[segment], vehicle=vehicle))
    assert resp.json()["status"] == RouteStatus.VALID


def test_excessive_length_warning():
    segments = [{**BASE_SEGMENT, "length_km": 500.0}, {**BASE_SEGMENT, "from_node": "B", "to_node": "C", "length_km": 450.0}]
    resp = client.post("/validate-route", json=make_payload(segments=segments))
    body = resp.json()
    assert body["status"] == RouteStatus.WARNING
    assert "EXCESSIVE_TOTAL_LENGTH" in body["violated_rules"]
    assert body["explanation"]


# ---------------------------------------------------------------------------
# Priority: not_permitted beats warning
# ---------------------------------------------------------------------------


def test_not_permitted_takes_priority_over_warning():
    # Segment both time-restricted (warning) AND hazmat-restricted (not_permitted)
    segment = {**BASE_SEGMENT, "hazmat_restricted": True, "time_restricted": True}
    vehicle = {**BASE_VEHICLE, "carries_hazmat": True}
    resp = client.post("/validate-route", json=make_payload(segments=[segment], vehicle=vehicle))
    body = resp.json()
    assert body["status"] == RouteStatus.NOT_PERMITTED
    assert "HAZMAT_RESTRICTED" in body["violated_rules"]


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_missing_segments_returns_422():
    payload = {"route_id": "x", "vehicle": BASE_VEHICLE}
    resp = client.post("/validate-route", json=payload)
    assert resp.status_code == 422


def test_empty_segments_returns_422():
    payload = make_payload(segments=[])
    resp = client.post("/validate-route", json=payload)
    assert resp.status_code == 422


def test_negative_weight_returns_422():
    vehicle = {**BASE_VEHICLE, "weight_t": -1.0}
    resp = client.post("/validate-route", json=make_payload(vehicle=vehicle))
    assert resp.status_code == 422
