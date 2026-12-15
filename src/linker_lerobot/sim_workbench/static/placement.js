import { decodeCameraFrame, drawCameraFrame } from "./camera_frame.js";
import { apiBase, el, handle, sceneInfo } from "./ui.js";

const canvas = el("policy-ball-camera");
const scene = el("policy-scene");
const status = el("policy-ball-status");
let frame, selectedLayout, gesture, loading = false, custom = false, revision = 0;
let onState = () => {};

export function placementBusy() {
  return loading || !!gesture || ((custom || !!scene.value) && !frame);
}

export function placementRequest() {
  if (placementBusy()) throw Error("请等待位置预览就绪。");
  return custom || scene.value ? { placement_id: frame.id } : {};
}

export const placementScene = () => scene.value || (custom && frame?.scene) || "";

async function requestFrame(route, values, version) {
  const response = await fetch(apiBase + "placement/" + route, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(values),
  });
  if (!response.ok) throw Error((await response.json()).error || "载入物体位置失败");
  const image = await decodeCameraFrame(await response.blob());
  try {
    if (revision !== version) return false;
    drawCameraFrame(canvas, image);
    const xy = JSON.parse(response.headers.get("X-Ball-XY"));
    frame = { id: response.headers.get("X-Placement-Id"), scene: response.headers.get("X-Scene") };
    el("policy-ball-xy").textContent = "X " + xy[0].toFixed(4) + " m · Y " + xy[1].toFixed(4) + " m";
    return true;
  } finally {
    image.close?.();
  }
}

export async function loadPlacement(keep = false) {
  const previous = keep && custom ? selectedLayout : null;
  selectedLayout = previous;
  const version = ++revision;
  gesture = null;
  custom = !!previous;
  frame = null;
  loading = true;
  status.textContent = "正在渲染头部相机…";
  el("policy-ball-xy").textContent = "";
  onState();
  try {
    if (await requestFrame("preview", {
      scene: scene.value || null,
      pose_id: el("policy-pose").value || "home",
      previous,
    }, version)) showSource();
  } catch (error) {
    if (revision === version) status.textContent = error.message;
  } finally {
    if (revision === version) { loading = false; onState(); }
  }
}

function showSource() {
  const task = sceneInfo(frame.scene).label;
  status.textContent = task + " · " + (custom ? "自定义起点" : scene.value ? "场景默认起点" : "沿用实时布局");
}

function coordinates(event) {
  const bounds = canvas.getBoundingClientRect();
  const clamp = (value) => Math.min(1, Math.max(0, value));
  return [clamp((event.clientX - bounds.left) / bounds.width), clamp((event.clientY - bounds.top) / bounds.height)];
}

// Keep a single render in flight; each destination is relative to the original grab point.
async function move(drag) {
  if (drag.busy) return;
  drag.busy = true;
  try {
    while (gesture === drag && drag.next) {
      const target = drag.next;
      drag.next = null;
      if (await requestFrame("drag", { frame_id: drag.frame, origin: drag.origin, target }, drag.version)) {
        custom = true;
        selectedLayout = frame.id;
        showSource();
      }
    }
  } catch (error) {
    if (gesture === drag) {
      status.textContent = error.message;
      gesture = null;
    }
  } finally {
    drag.busy = false;
    if (gesture === drag && drag.ended) gesture = null;
    onState();
  }
}

export function setupPlacement(updateState, changeScene) {
  onState = updateState;
  scene.onchange = handle(async () => {
    await loadPlacement();
    await changeScene();
  });
  el("policy-reload-layout").onclick = handle(async () => {
    await loadPlacement();
    await changeScene();
  });
  el("policy-pose").addEventListener("change", () => loadPlacement(true));
  canvas.onpointerdown = (event) => {
    if (!frame || loading || gesture || event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    gesture = { frame: frame.id, origin: coordinates(event), pointer: event.pointerId, version: revision };
    onState();
  };
  canvas.onpointermove = (event) => {
    if (gesture?.pointer !== event.pointerId || gesture.ended) return;
    gesture.next = coordinates(event);
    move(gesture);
  };
  canvas.onpointerup = (event) => {
    if (gesture?.pointer !== event.pointerId) return;
    const target = coordinates(event);
    gesture.ended = true;
    if (target.some((v, i) => v !== gesture.origin[i])) gesture.next = target;
    move(gesture);
  };
  canvas.onpointercancel = () => {
    if (gesture) { gesture.ended = true; move(gesture); }
  };
}

// Refresh the follow-live preview on each visit; preserve an explicitly selected layout.
export function openPlacement() {
  if (loading || (frame && (custom || scene.value))) return;
  return loadPlacement();
}
