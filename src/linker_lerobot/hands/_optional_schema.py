"""HTTP request schemas for arm-only installations without the optional hand package.

No hand execution/storage logic lives here; full installations use upstream types.
"""

from pydantic import BaseModel, ConfigDict, Field


class PrimitiveRejectedError(ValueError):
    def __init__(self, reason: str, code: str = "primitive_unavailable"):
        super().__init__(reason)
        self.code = code
        self.reason = reason


class PoseFrame(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    name: str = Field(pattern=r"^[a-z_][a-z0-9_]*$", max_length=64)
    positions: list[float] = Field(min_length=1, max_length=64)
    duration: float = Field(default=0.6, ge=0.2, le=60)


class PoseDraft(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    name: str = Field(pattern=r"^[a-z0-9_]+$", max_length=64)
    description: str = Field(default="", max_length=2000)
    keyframes: list[PoseFrame] = Field(min_length=1, max_length=100)
    revision: str = ""  # Empty means create, never silently overwrite.
