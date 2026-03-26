from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class RouteStatus(str, Enum):
    VALID = "valid"
    WARNING = "warning"
    NOT_PERMITTED = "not_permitted"


class RouteSegment(BaseModel):
    from_node: str = Field(..., description="Origin node identifier")
    to_node: str = Field(..., description="Destination node identifier")
    road_class: str = Field(..., description="Road class, e.g. motorway, primary, residential")
    length_km: float = Field(..., ge=0, description="Segment length in kilometres")
    hazmat_restricted: bool = Field(False, description="True if hazardous materials are prohibited")
    permit_required: bool = Field(False, description="True if a special permit is required")
    weight_limit_t: Optional[float] = Field(None, ge=0, description="Maximum vehicle weight in tonnes; None means no limit")
    time_restricted: bool = Field(False, description="True if time-of-day restrictions apply")


class Vehicle(BaseModel):
    type: str = Field(..., description="Vehicle type, e.g. truck, van, car")
    weight_t: float = Field(..., ge=0, description="Vehicle weight in tonnes")
    carries_hazmat: bool = Field(False, description="True if the vehicle is carrying hazardous materials")
    has_special_permit: bool = Field(False, description="True if the driver holds a special-use permit")


class RouteValidationRequest(BaseModel):
    route_id: str = Field(..., description="Unique identifier for this route selection")
    segments: list[RouteSegment] = Field(..., min_length=1, description="Ordered list of route segments")
    vehicle: Vehicle = Field(..., description="Vehicle details for the journey")


class RouteValidationResponse(BaseModel):
    route_id: str
    status: RouteStatus
    explanation: Optional[str] = Field(
        None,
        description="Human-readable explanation; required for warning and not_permitted",
    )
    violated_rules: list[str] = Field(
        default_factory=list,
        description="Identifiers of rules that triggered a warning or not_permitted result",
    )
