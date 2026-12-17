import { api, cameraLabel, el, handle, node, notice, sceneInfo } from "./ui.js";
import { loadLocations, recordLocationId, renderLocations, setupLocations } from "./locations.js";
import { updateCameraView } from "./camera.js";
import { refreshPoses, renderPoseControls, setupPoses } from "./poses.js";
import { openReview, pauseReview } from "./review.js";
import { openPolicy, refreshJobs } from "./policy.js";

const initial = {
  connected: false,
  recording: false,
  joints: [],
  cameras: [],
  frames: 0,
  sim_time: 0,
};
let session = initial;
let environment = {};
let busy = false;
let pendingCommands = 0;
let lastCommand = Promise.resolve();
const teachingCommands = new Set(["jog", "hand", "nudge", "set_jog_speed"]);
let side = "right",
  part = "arm",
  camera = "",
  page = "";
let jointRows = new Map();
let sessionGeneration = 0,
  polling = false;
const defaultCameras = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"];
const channelNames = {
  thumb_cmc_pitch: "拇指屈伸",
  thumb_cmc_yaw: "拇指对掌",
  index_mcp_pitch: "食指",
  middle_mcp_pitch: "中指",
  ring_mcp_pitch: "无名指",
  pinky_mcp_pitch: "小指",
};

function navigate() {
  const name = document.documentElement.dataset.mount ? "policy" : location.hash.slice(1);
  page = ["live", "review", "policy"].includes(name) ? name : "live";
  document.querySelectorAll(".page").forEach((p) => (p.hidden = p.id !== page));
  document.querySelectorAll("nav a").forEach((a) => {
    if (a.hash === "#" + page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  const title = { live: "实时控制", review: "数据回放", policy: "模型评测" }[page];
  el("page-title").textContent = page === "live" ? "双臂 / O6 遥操与录制" : title;
  el("current-page").textContent = title;
  notice();
  if (page !== "review") handle(refreshPoses)();
  if (page === "review") handle(openReview)();
  else pauseReview();
  if (page === "policy") handle(openPolicy)();
  if (page === "live") renderSession();
  else updateCameraView(null);
  el("main-content").scrollTo(0, 0);
}
function command(name, payload = {}) {
  if (busy) return;
  // Only lifecycle changes lock the controls. Queue teaching inputs in order
  // so quick open/close, jog and speed changes are all acknowledged.
  const exclusive = !teachingCommands.has(name);
  if (exclusive) busy = true;
  pendingCommands++;
  sessionGeneration++;
  renderSession();
  const result = lastCommand.then(async () => {
    try {
      notice();
      session = await api("session/" + name, payload);
      if (name === "save") notice("回合已保存，可在数据回放中查看。");
      if (name === "discard") notice("已丢弃本次回合。");
    } finally {
      pendingCommands--;
      if (exclusive) busy = false;
      renderSession();
    }
  });
  lastCommand = result.catch(() => {});
  return result;
}
function wireCommand(id, payload = () => ({})) {
  el(id).onclick = handle(() => command(id, payload()));
}
["connect", "disconnect", "reset", "save"].forEach((id) =>
  wireCommand(id),
);
el("push").onclick = handle(() => command(sceneInfo(session.scene).demo));
el("scene-choice").onchange = handle(() => command("select_scene", { scene: el("scene-choice").value }));
setupPoses(command);
setupLocations(renderSession, () => { if (page === "review") handle(openReview)(); });
wireCommand("record", () => ({
  location_id: recordLocationId(),
  pose_id: el("record-pose").value,
  dataset: el("dataset-name").value.trim(),
  task: el("record-task").value.trim(),
  capture_size: el("capture-size").value || null,
}));
el("discard").onclick = handle(() => {
  if (confirm("丢弃本次尚未保存的回合？")) return command("discard");
});

const previewSize = el("preview-size");
const captureSize = el("capture-size");
captureSize.value = localStorage.getItem("simCaptureSize") || "";
captureSize.onchange = () => {
  localStorage.setItem("simCaptureSize", captureSize.value);
};
const savedSize = localStorage.getItem("simPreviewSize");
if ([...previewSize.options].some((option) => option.value === savedSize)) {
  previewSize.value = savedSize;
}
previewSize.onchange = () => {
  localStorage.setItem("simPreviewSize", previewSize.value);
  renderCamera();
};

function renderCamera() {
  const available = session.cameras?.length ? session.cameras : defaultCameras;
  if (!available.includes(camera)) camera = available[0];
  const choices = el("cam-choices");
  if (choices.dataset.names !== available.join()) {
    choices.dataset.names = available.join();
    choices.replaceChildren(
      ...available.map((key) => {
        const btn = node("button", cameraLabel(key));
        btn.dataset.name = key;
        btn.onclick = () => {
          camera = key;
          renderCamera();
        };
        return btn;
      }),
    );
  }
  for (const btn of choices.children) {
    btn.disabled = !session.connected;
    btn.setAttribute("aria-pressed", btn.dataset.name === camera);
  }
  const blocked = !session.connected ? "连接仿真后可拖动桌面物体。"
    : session.recording ? "录制期间暂停物体拖动。"
    : session.motion ? "示范执行期间暂停物体拖动。"
    : busy ? "正在更新仿真。"
    : "";
  updateCameraView(session.connected ? camera : null, previewSize.value, session.revision, blocked, pendingCommands > 0);
  el("cam-tag").textContent = session.connected
    ? cameraLabel(camera)
    : "未连接";
  el("cam-tag").classList.toggle("on", session.connected);
}
function createJointRow(j) {
  const row = node("div", undefined, "joint");
  const desc = node("div");
  const name = j.name.split(".")[1];
  desc.append(
    node("strong", channelNames[name] || "关节 " + name.split("_").pop()),
  );
  const feedback = node("small");
  desc.append(feedback);
  const inputs = ["range", "number"].map((type) => {
    const input = node("input");
    Object.assign(input, {
      type,
      min: j.min,
      max: j.max,
      step: "any",
      value: j.target,
    });
    if (type === "range") input.step = "0.001";
    input.setAttribute(
      "aria-label",
      j.name + (type === "range" ? " 滑动目标" : " 目标弧度"),
    );
    input.onchange = handle(() => {
      const value = input.valueAsNumber;
      if (!Number.isFinite(value) || value < j.min || value > j.max) {
        input.value = j.target;
        throw Error("请输入关节限位内的目标弧度。");
      }
      for (const other of inputs) {
        if (other !== input) other.value = value;
      }
      return command("jog", { joint: j.name, value });
    });
    return input;
  });
  inputs[0].oninput = () =>
    (inputs[1].value = Number(inputs[0].value).toFixed(3));
  row.append(desc, ...inputs);
  return { row, feedback, inputs };
}
const jogSpeed = el("jog-speed");
jogSpeed.onchange = handle(async () => {
  if (!jogSpeed.reportValidity()) {
    jogSpeed.value = session.jog_speed_deg_s ?? 15;
    return;
  }
  await command("set_jog_speed", { degrees_per_second: jogSpeed.valueAsNumber });
});

function renderJoints() {
  jogSpeed.disabled = busy || !!session.motion;
  if (document.activeElement !== jogSpeed && session.jog_speed_deg_s != null)
    jogSpeed.value = session.jog_speed_deg_s;
  const tcp = session.tcp?.[side];
  el("tcp").textContent = tcp
    ? ["X", "Y", "Z"]
        .map((axis, i) => axis + " " + tcp[i].toFixed(3))
        .join("   ") + " m"
    : "";

  const available = (session.joints || []).filter((j) =>
    j.name.startsWith(side + "_" + part + "."),
  );
  const list = el("joints");
  if (
    available.map((j) => j.name).join() !== list.dataset.names ||
    !list.hasChildNodes()
  ) {
    jointRows = new Map(available.map((j) => [j.name, createJointRow(j)]));
    list.dataset.names = available.map((j) => j.name).join();
    list.replaceChildren(...Array.from(jointRows.values(), (x) => x.row));
    if (!available.length)
      list.append(node("p", "连接仿真后可读取并调整关节。", "empty"));
  }
  for (const j of available) {
    const { feedback, inputs } = jointRows.get(j.name);
    feedback.textContent = "实测 " + Number(j.value).toFixed(3);
    const editing = inputs.includes(document.activeElement);
    for (const input of inputs) {
      input.disabled = busy || !!session.motion;
      if (!busy && !editing)
        input.value =
          input.type === "number" ? Number(j.target).toFixed(3) : j.target;
    }
  }
}
for (const id of ["side", "part"]) {
  el(id).onclick = (event) => {
    if (!event.target.dataset.value) return;
    if (id === "side") side = event.target.dataset.value;
    else part = event.target.dataset.value;
    for (const btn of el(id).children)
      btn.setAttribute("aria-pressed", btn === event.target);
    renderJoints();
  };
}
for (const axis of ["x", "y", "z"])
  for (const sign of [-1, 1]) {
    const button = node(
      "button",
      axis.toUpperCase() + (sign < 0 ? " −" : " +"),
    );
    button.onclick = handle(() =>
      command("nudge", {
        side,
        axis,
        delta: sign * Number(el("nudge-step").value),
      }),
    );
    el("nudge-buttons").append(button);
  }
for (const button of document.querySelectorAll("[data-closure]")) {
  button.onclick = handle(() =>
    command("hand", { side, closure: Number(button.dataset.closure) }),
  );
}

function renderSession() {
  const { connected, recording, motion } = session;
  renderPoseControls(session, busy);
  renderLocations(session, busy);
  el("online-state").classList.toggle("on", connected);
  el("online-state").textContent = connected ? "仿真已连接" : "仿真未连接";
  if (page !== "live" && page) return;
  el("sim-clock").textContent = Number(session.sim_time || 0).toFixed(2) + " s";
  const blocked = busy || !connected || !!motion;
  const scene = sceneInfo(session.scene);
  if (session.scene) {
    el("scene-choice").value = session.scene;
    const label = scene.task;
    const taskInput = el("record-task");
    if (taskInput.value === taskInput.defaultValue) taskInput.value = label;
    taskInput.defaultValue = label;
  }
  el("scene-choice").disabled = !session.scene || busy || connected;
  el("connect").disabled =
    busy || connected || environment.urdf_ready === false;
  el("disconnect").disabled = blocked || recording;
  el("reset").disabled = blocked || recording;
  el("push").disabled = blocked;
  el("record").disabled =
    blocked ||
    recording ||
    !recordLocationId() ||
    !el("dataset-name").value.trim() ||
    !el("record-task").value.trim();
  el("save").disabled = blocked || !recording || !session.frames;
  el("discard").disabled = blocked || !recording;
  for (const id of ["dataset-name", "record-task", "capture-size"])
    el(id).disabled = recording || busy;
  if (recording) {
    el("dataset-name").value = session.dataset;
    el("record-task").value = session.task;
    if (session.capture_size) {
      const size = session.capture_size.join("x");
      captureSize.value = [...captureSize.options].some((option) => option.value === size) ? size : "";
    }
  }
  el("record-state").textContent = recording
    ? "●  录制中 · " + session.frames + " 帧"
    : "待机";
  el("demo-title").textContent = session.scene ? "右手" + scene.label : "右手示范";
  if (!session.scene) {
    el("push-note").textContent = "";
  } else if (scene.demo === "pick_place") {
    const score = session.task_status;
    const stages = [
      ["grasped", "握持"], ["lifted", "抬升"], ["transported", "运至盒口"], ["released", "释放"],
    ];
    const progress = stages.filter(([key]) => score?.[key]).map(([, label]) => label);
    if (score?.success) progress.push("已落稳");
    el("push-note").textContent = progress.join(" · ") ||
      (motion ? "正在接近" + scene.object + "…" : "将" + scene.object + "抓起并放入银灰色盒子。");
  } else {
    const result = session.push_result;
    el("push-note").textContent = motion
      ? "正在执行推球示范…"
      : result
        ? (result.success ? "示范完成" : "示范结束") +
          " · 指尖" + (result.contact ? "已接触" : "未接触") +
          " · 移动 " + (100 * result.distance_m).toFixed(1) + " cm"
        : "执行 9 秒示范。先开始录制可保存此轨迹。";
  }
  for (const button of document.querySelectorAll(
    "#nudge-buttons button,[data-closure]",
  ))
    button.disabled = blocked;
  renderCamera();
  renderJoints();
}
for (const id of ["record-task", "dataset-name"])
  el(id).oninput = renderSession;
el("environment").onclick = () => el("env-dialog").showModal();
el("close-env").onclick = () => el("env-dialog").close();
async function refreshEnvironment() {
  environment = await api("environment");
  el("device").textContent = environment.device || "";
  captureSize.options[0].textContent = `工作站默认 · ${environment.width} × ${environment.height}`;
  el("cam-format").textContent = environment.fps + " Hz";
  const items = [
    ["物理引擎", "MuJoCo " + environment.mujoco_version],
    ["设备", environment.device],
    [
      "URDF" + (environment.urdf_ready ? " · 已就绪" : " · 缺少文件"),
      environment.urdf,
    ],
    ["默认数据目录", environment.data_root],
    ["评测目录", environment.output_root],
    ["默认目录可用空间", Number(environment.free_gib).toFixed(1) + " GiB"],
  ];
  el("env-info").replaceChildren(
    ...items.flatMap(([title, value]) => [
      node("dt", title),
      node("dd", value),
    ]),
  );
}
async function poll() {
  if (polling || pendingCommands || document.hidden) return;
  polling = true;
  const gen = sessionGeneration;
  try {
    const next = await api("session");
    if (gen === sessionGeneration) {
      session = next;
      renderSession();
      if (next.error) notice(next.error);
    }
    if (page === "policy") await refreshJobs();
  } finally {
    polling = false;
  }
}
// Use the same theme preference as the hardware acquisition workbench.
const themeKey = "linker-theme";
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const label = theme === "light" ? "切换深色主题" : "切换浅色主题";
  el("theme-toggle").setAttribute("aria-label", label);
  el("theme-toggle").title = label;
}
let initialTheme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
try {
  const saved = localStorage.getItem(themeKey);
  if (saved === "light" || saved === "dark") initialTheme = saved;
} catch { /* Restricted browser storage still permits an in-memory theme. */ }
setTheme(initialTheme);
el("theme-toggle").onclick = () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  setTheme(next);
  try { localStorage.setItem(themeKey, next); } catch { /* Private browsing. */ }
};
window.addEventListener("hashchange", navigate);
navigate();
handle(refreshEnvironment)();
if (!document.documentElement.dataset.mount) handle(loadLocations)();
async function refreshLoop() {
  await handle(poll)();
  setTimeout(refreshLoop, page === "live" && session.connected ? 125 : 850);
}
refreshLoop();
