"""Gesture catalog and pose edits; all active-session operations use the control queue."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from linker_lerobot.hands.poses import PoseDraft
from linker_lerobot.web.routers.session import _await_request, _require_session

router = APIRouter(prefix="/api/session", tags=["gestures"])
Side = Literal["left", "right"]


class PoseRequest(BaseModel):
    side: Side
    draft: PoseDraft


class PreviewRequest(PoseRequest):
    token: str | None = None


class DeleteRequest(BaseModel):
    side: Side
    name: str
    revision: str = Field(min_length=1)


class MenuRequest(BaseModel):
    side: Side
    names: list[str] = Field(max_length=200)


class SideRequest(BaseModel):
    side: Side


def operation(kind, **kw):
    return _await_request(_require_session().request("gesture_" + kind, **kw))


@router.get("/primitives")
def catalog(side: Side = "right"):
    return operation("catalog", side=side)


@router.get("/hand-poses")
def library(side: Side = "right"):
    return operation("library", side=side)


@router.get("/hand-pose")
def capture(side: Side = "right"):
    return operation("capture", side=side)


@router.put("/hand-poses")
def save(body: PoseRequest):
    return operation("save", **body.model_dump())


@router.post("/hand-poses/delete")
def delete(body: DeleteRequest):
    return operation("delete", **body.model_dump())


@router.put("/primitive-menu")
def menu(body: MenuRequest):
    return operation("menu", **body.model_dump())


@router.post("/primitive/preview")
def preview(body: PreviewRequest):
    return operation("preview", **body.model_dump())


@router.post("/primitive/stop")
def stop(body: SideRequest):
    return operation("stop", **body.model_dump())


class EditToken(BaseModel):
    token: str = Field(min_length=1, max_length=64)


class SpeedRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid", strict=True)
    speed: float = Field(ge=0.25, le=3.0)


class LiveRequest(EditToken):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid", strict=True)
    side: Side
    sequence: int = Field(ge=0)
    updates: dict[str, float] = Field(default_factory=dict, max_length=64)


@router.put("/primitive/speed")
def speed(body: SpeedRequest):
    return operation("speed", speed=body.speed)


@router.post("/hand-poses/live")
def live(body: LiveRequest):
    return operation("live", **body.model_dump())


@router.post("/hand-poses/live/stop")
def live_stop(body: LiveRequest):
    return operation("live_stop", **body.model_dump())


@router.post("/hand-poses/edit/begin")
def begin_edit():
    return operation("edit_begin")


@router.post("/hand-poses/edit/heartbeat")
def heartbeat_edit(body: EditToken):
    return operation("edit_heartbeat", token=body.token)


@router.post("/hand-poses/edit/release")
def release_edit(body: EditToken):
    return operation("edit_release", token=body.token)


@router.post("/teleop/resume")
def resume_input():
    return operation("input_resume")
