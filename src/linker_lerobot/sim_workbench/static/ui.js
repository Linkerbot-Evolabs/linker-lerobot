export const apiBase = (document.documentElement.dataset.mount || "") + "/api/";
export const el = (id) => document.getElementById(id);
export const cameraLabel = (name) =>
  ({
    base_0_rgb: "头部相机",
    left_wrist_0_rgb: "左腕相机",
    right_wrist_0_rgb: "右腕相机",
  })[name.replace(/^observation\.images\./, "")] || name;

const scenes = {
  push_ball: {
    label: "推球", object: "黄球", demo: "push",
    task: "Push the yellow ball with the right hand.",
  },
  ball_in_box: {
    label: "抓球入盒", object: "黄球", demo: "pick_place",
    task: "Pick up the yellow ball with the right hand and place it in the silver box.",
  },
  durian_in_box: {
    label: "抓模拟榴莲入盒", object: "模拟榴莲", demo: "pick_place",
    task: "Pick up the durian with the right hand and place it in the silver box.",
  },
};

// Early recordings and policy jobs used the original push-ball scene.
export const sceneInfo = (id) => scenes[id] || scenes.push_ball;

export function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}
export function notice(message = "") {
  el("notice").hidden = !message;
  el("notice").textContent = message;
}
export async function api(path, payload) {
  const options = { cache: "no-store" };
  if (payload !== undefined)
    Object.assign(options, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  const response = await fetch(apiBase + path, options);
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw Error(
      detail.error ||
        detail.detail ||
        response.status + " " + response.statusText,
    );
  }
  return response.json();
}
export function handle(fn) {
  return (...args) =>
    Promise.resolve()
      .then(() => fn(...args))
      .catch((error) => notice(error.message));
}
