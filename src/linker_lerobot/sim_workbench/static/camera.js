import { apiBase, api, cameraLabel, el } from "./ui.js";

import { decodeCameraFrame, drawCameraFrame } from "./camera_frame.js";

const canvas = el("live-image");
const cameraState = el("camera-state");
const viewport = el("camera-viewport");
const status = el("object-drag-status");
const grip = el("object-grip");
const instruction = "按住相机画面里的物体，可沿桌面拖动。";
let view = null;
let gesture = null;

function releaseCapture(drag) {
  if (viewport.hasPointerCapture(drag.pointerId)) viewport.releasePointerCapture(drag.pointerId);
}

async function flushDrag(drag) {
  if (drag.picking || drag.sending) return;
  drag.sending = true;
  try {
    // The unacknowledged destination can be replaced by newer mouse/touch events.
    while (drag.selection && drag.pending) {
      const destination = drag.pending;
      drag.pending = null;
      const result = await api("session/drag_object", { selection: drag.selection, ...destination });
      drag.position = result.position;
    }
  } catch (error) {
    drag.finished = true;
    if (!drag.cancelled) status.textContent = error.message;
    drag.failed = true;
  } finally {
    if (drag.finished) {
      if (drag.selection) {
        try {
          await api("session/release_object", { selection: drag.selection });
        } catch (error) {
          if (!drag.cancelled) status.textContent = error.message;
          drag.failed = true;
        }
      }
      if (!drag.cancelled && !drag.failed && drag.object) {
        status.textContent = drag.position
          ? drag.object + " 已移动 · X " + drag.position[0].toFixed(3) + " m · Y " + drag.position[1].toFixed(3) + " m"
          : "已点选 " + drag.object + "。按住并移动可调整位置。";
      }
      releaseCapture(drag);
      viewport.classList.remove("dragging");
      grip.hidden = true;
      gesture = null;
    }
    drag.sending = false;
  }
}

function cancelDrag() {
  if (!gesture) return;
  const drag = gesture;
  drag.cancelled = drag.finished = true;
  drag.pending = null;
  grip.hidden = true;
  viewport.classList.remove("dragging");
  releaseCapture(drag);
  status.textContent = view?.blocked || instruction;
  void flushDrag(drag);
}

function disablePicking() {
  delete canvas.dataset.frameId;
  viewport.classList.remove("editable");
}

async function loadFrame(stream, revision) {
  const request = new AbortController();
  stream.request = request;
  const editVersion = stream.editVersion;
  let frame;
  try {
    const query = new URLSearchParams({ size: stream.size, r: revision });
    if (stream.editable) query.set("editable", "1");
    const response = await fetch(apiBase + "cameras/" + encodeURIComponent(stream.camera) + ".jpg?" + query, {
      cache: "no-store",
      signal: request.signal,
      headers: stream.etag ? { "If-None-Match": stream.etag } : {},
    });
    if (response.status === 304 && stream.etag) {
      if (stream !== view) return;
    } else {
      if (!response.ok) throw Error("相机画面获取失败（" + response.status + "）");
      frame = await decodeCameraFrame(await response.blob());
      if (stream !== view) return;
      drawCameraFrame(canvas, frame);
      stream.etag = response.headers.get("ETag");
      canvas.hidden = false;
      cameraState.hidden = true;
      const label = cameraLabel(stream.camera) + "实时画面";
      if (canvas.getAttribute("aria-label") !== label) canvas.setAttribute("aria-label", label);
    }

    // Enable picking only for these pixels and only if no command has since
    // invalidated the coordinate system captured with the frame.
    const current = editVersion === stream.editVersion;
    const frameId = response.headers.get("X-Frame-Id");
    if (current && stream.editable && frameId) {
      canvas.dataset.frameId = frameId;
      viewport.classList.add("editable");
    } else {
      disablePicking();
    }
    if (current) {
      if (stream.editable && !frameId) status.textContent = "当前预览未提供可编辑画面。";
      else if (stream.revision == null || stream.frameError) status.textContent = stream.blocked || instruction;
      stream.revision = revision;
      stream.frameError = false;
    }
  } catch (error) {
    if (stream === view && !request.signal.aborted) {
      stream.frameError = true;
      disablePicking();
      status.textContent = error.message;
      if (canvas.hidden) cameraState.textContent = "等待相机画面 · " + error.message;
    }
  } finally {
    frame?.close?.();
    stream.request = null;
  }
}

export function updateCameraView(camera, size, revision, blocked = "", commandPending = false) {
  const editable = !blocked && !commandPending;
  if (!view || camera !== view.camera || size !== view.size) {
    cancelDrag();
    disablePicking();
    view?.request?.abort();
    view = { camera, size, blocked, editable, editVersion: 0 };
    if (camera) {
      const label = "正在载入" + cameraLabel(camera) + "画面…";
      status.textContent = blocked || label;
      if (canvas.hidden) cameraState.textContent = label;
    } else {
      canvas.hidden = true;
      cameraState.textContent = "连接仿真后显示实时相机画面";
      cameraState.hidden = false;
      status.textContent = blocked || instruction;
    }
  } else if (blocked !== view.blocked || editable !== view.editable) {
    cancelDrag();
    disablePicking();
    view.blocked = blocked;
    view.editable = editable;
    view.editVersion++;
    // Keep the last decoded image visible. When editing resumes, even a
    // paused simulation needs a fresh picking token for the same revision.
    if (editable) view.revision = null;
    status.textContent = blocked || instruction;
  }
  if (camera && !view.request && revision !== view.revision) void loadFrame(view, revision);
}

// object-fit: contain centers the actual JPEG inside the viewport.
function imagePoint(event, drag) {
  const area = viewport.getBoundingClientRect();
  const scale = Math.min(area.width / drag.width, area.height / drag.height);
  const width = scale * drag.width, height = scale * drag.height;
  const px = event.clientX - area.left, py = event.clientY - area.top;
  const x = (px - (area.width - width) / 2) / width;
  const y = (py - (area.height - height) / 2) / height;
  if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1)) return null;
  grip.style.left = px + "px";
  grip.style.top = py + "px";
  return { x, y };
}

viewport.onpointerdown = async (event) => {
  const frameId = canvas.dataset.frameId;
  if (!frameId || gesture || event.button !== 0 || !event.isPrimary) return;
  const drag = {
    width: canvas.width,
    height: canvas.height,
    pointerId: event.pointerId,
    picking: true,
  };
  const point = imagePoint(event, drag);
  if (!point) return;
  event.preventDefault();
  gesture = drag;
  drag.last = point;
  viewport.setPointerCapture(drag.pointerId);
  status.textContent = "正在选取物体…";
  try {
    const result = await api("session/pick_object", { frame_id: frameId, ...point });
    drag.selection = result.selection;
    drag.object = result.object;
    if (drag.cancelled) return;
    if (!drag.selection) {
      drag.finished = true;
      status.textContent = "此处没有可拖动的物体。";
    } else if (!drag.finished) {
      status.textContent = "已选中 " + drag.object + " · 拖动调整位置";
      viewport.classList.add("dragging");
      grip.hidden = false;
    }
  } catch (error) {
    drag.finished = true;
    drag.failed = true;
    if (!drag.cancelled) status.textContent = error.message;
  } finally {
    drag.picking = false;
    void flushDrag(drag);
  }
};

function updateDestination(event) {
  const drag = gesture;
  if (!drag || drag.finished || event.pointerId !== drag.pointerId) return;
  const point = imagePoint(event, drag);
  if (point && (point.x !== drag.last.x || point.y !== drag.last.y)) {
    drag.pending = drag.last = point;
  }
  if (event.type === "pointerup") drag.finished = true;
  void flushDrag(drag);
}
viewport.onpointermove = updateDestination;
viewport.onpointerup = updateDestination;
viewport.onlostpointercapture = viewport.onpointercancel = (event) => {
  if (gesture?.pointerId === event.pointerId && !gesture.finished) cancelDrag();
};
window.addEventListener("blur", cancelDrag);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) cancelDrag();
});
