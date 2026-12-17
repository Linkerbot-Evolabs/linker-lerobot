import { openPlacement, placementBusy, placementRequest, placementScene, setupPlacement } from "./placement.js";
import { setupModelRegistry } from "./model_registry.js";
import { jobLocationId, loadJobLocations } from "./locations.js";
import { showFingerMotion } from "./finger_motion.js";
import { apiBase, api, el, handle, node, notice, sceneInfo } from "./ui.js";
let deleting = false;
let models = [],
  jobs = [],
  selected = new URLSearchParams(location.search).get("job") || "",
  jobVersion = 0,
  launching = false;
const statuses = {
  queued: "排队中",
  loading: "加载模型",
  running: "推理中",
  completed: "已完成",
  cancelled: "已停止",
  failed: "失败",
};
const active = (job) => ["queued", "loading", "running"].includes(job.status);
function resultLabel(job) {
  if (job.task_success === true) return "入盒成功";
  if (job.task_success === false) return "未完成入盒";
  return statuses[job.status] || job.status;
}
const jobPath = (job) => "jobs/" + encodeURIComponent(job.id);
const jobFile = (job, file) => apiBase + jobPath(job) + "/" + file;
const videoSize = el("job-video-size");
const videoPreference = "sim-job-video-resolution";
try {
  const saved = localStorage.getItem(videoPreference);
  if ([...videoSize.options].some((option) => option.value === saved)) videoSize.value = saved;
} catch { /* Use default. */ }
videoSize.onchange = () => {
  try { localStorage.setItem(videoPreference, videoSize.value); } catch { /* Private window. */ }
};

function updateLength() {
  const secondsMode = el("length-mode").value === "seconds";
  el("steps-field").hidden = secondsMode;
  el("seconds-field").hidden = !secondsMode;
  el("steps").disabled = secondsMode;
  el("duration-s").disabled = !secondsMode;
  const fps = models.find((m) => m.id === el("model").value)?.fps;
  const seconds = el("duration-s").valueAsNumber;
  el("duration-s").setCustomValidity(secondsMode && !(seconds > 0) ? "请输入大于零的秒数。" : "");
  const steps = secondsMode ? Math.ceil(Number((seconds * fps).toPrecision(15))) : el("steps").valueAsNumber;
  el("length-hint").textContent = fps && steps > 0
    ? `${fps} Hz · ${steps} 步 · ${Number((steps / fps).toFixed(4))} 秒仿真时间`
    : "";
}
el("length-mode").onchange = updateLength;
el("duration-s").oninput = updateLength;
el("steps").oninput = updateLength;

const rtcPreferences = new Map();

function updateRtc(model) {
  const toggle = el("rtc-enabled");
  const prefix = el("rtc-prefix-steps");
  const modelId = model?.id || "";
  if (!rtcPreferences.has(modelId)) rtcPreferences.set(modelId, { enabled: true, steps: 2 });
  const preference = rtcPreferences.get(modelId);
  const trainedLimit = model?.rtc_training_max_delay || 0;
  const chunk = el("chunk").valueAsNumber;
  const remaining = Number.isInteger(chunk) && chunk > 0 ? Math.max(0, model?.chunk_size - chunk) : 0;
  const limit = Math.min(trainedLimit, remaining || 0);
  let hint;
  if (!model) hint = "请选择模型权重。";
  else if (model.mode === "base_inference_only") hint = "基座预测模式保持初始关节目标，无法使用 RTC。";
  else if (!trainedLimit) hint = "此权重的配置未启用 RTC 训练。";
  else if (!limit) hint = "每次推进的步数须小于动作块长度（" + model.chunk_size + " 步），才能接续剩余动作。";
  toggle.disabled = !!hint;
  toggle.checked = !toggle.disabled && preference.enabled;
  prefix.disabled = !toggle.checked;
  el("rtc-prefix-field").hidden = !toggle.checked;
  if (prefix.dataset.model !== modelId || prefix.max !== String(limit)) {
    prefix.dataset.model = modelId;
    prefix.max = String(limit);
    prefix.value = limit ? String(Math.min(preference.steps, limit)) : "";
  }
  el("rtc-hint").textContent = hint || (toggle.checked
    ? `重规划时沿用上一动作块中尚未执行的前几步，本次可接续 1–${limit} 步。`
    : "每次推理独立生成一个动作块。");
}

el("rtc-enabled").onchange = (event) => {
  rtcPreferences.get(el("model").value).enabled = event.target.checked;
  updateModel(false);
};
el("rtc-prefix-steps").oninput = (event) => {
  if (event.target.validity.valid) rtcPreferences.get(el("model").value).steps = event.target.valueAsNumber;
};
el("chunk").oninput = () => updateModel(false);

function updateModel(updateTask) {
  const model = models.find((m) => m.id === el("model").value);
  if (updateTask) el("policy-task").value = model?.default_task || "";
  const base = model?.mode === "base_inference_only";
  const modeLabel = base ? "基座预测 · 保持初始关节目标" : "微调模型 · 闭环执行";
  const issues = (model?.issues || []).join(" · ");
  el("model-detail").textContent = model
    ? modeLabel + " · " + (issues || model.checkpoint)
    : "当前环境没有配置可用模型。";
  updateLength();
  el("chunk").max = model?.chunk_size || 50;
  updateRtc(model);
  el("run").disabled = !model?.ready || !jobLocationId() || launching || placementBusy() || jobs.some(active);
}
function renderJobs() {
  const list = el("job-list");
  const signature =
    jobs.map((j) => [j.id, j.status, j.task_success, j.completed_steps]).join("|") + selected;
  if (list.dataset.signature !== signature) {
    list.dataset.signature = signature;
    list.replaceChildren();
    for (const job of jobs) {
      const model = models.find((m) => m.id === job.model);
      const row = node(
        "button",
        undefined,
        "row" + (selected === job.id ? " selected" : ""),
      );
      row.append(
        node(
          "strong",
          (model?.label || job.model) +
            " · " +
            resultLabel(job),
        ),
        node("small", job.id),
      );
      row.onclick = () => {
        selected = job.id;
        renderJobs();
      };
      list.append(row);
    }
    if (!jobs.length) list.append(node("p", "尚无评测记录。"));
  }
  const job = jobs.find((j) => j.id === selected);
  el("job-state").textContent = job
    ? resultLabel(job)
    : "等待任务";
  el("job-state").classList.toggle("busy", !!job && active(job));
  el("job-empty").hidden = !!job;
  el("job-details").hidden = !job;
  showFingerMotion(job);
  updateModel(false);
  if (!job) return;
  el("job-id").textContent = job.id;
  const embedded = !!document.documentElement.dataset.mount;
  const link = new URL(embedded ? "/simulation?tab=policy" : location.href, location.origin);
  link.searchParams.set("job", job.id);
  if (!embedded) link.hash = "policy";
  el("job-id").target = embedded ? "_top" : "_self";
  el("job-id").href = link.href;
  el("job-output-path").textContent = job.output_dir || "";
  el("job-task").textContent = sceneInfo(job.scene).label + " · " + job.task;
  el("job-rtc").textContent = job.rtc_mode === "trained"
    ? `训练式 RTC · 已开启 · 接续 ${job.rtc_prefix_steps} 步`
    : "训练式 RTC · 已关闭";
  el("job-pose").hidden = !job.initial_pose_name;
  el("job-pose").textContent = job.initial_pose_name ? "初始姿态 · " + job.initial_pose_name : "";
  const ballXY = job.object_positions?.yellow_ball;
  el("job-ball").hidden = !ballXY;
  el("job-ball").textContent = ballXY ? sceneInfo(job.scene).object + "世界坐标 · X " + ballXY[0].toFixed(4) + " m · Y " + ballXY[1].toFixed(4) + " m" : "";
  el("progress").max = job.steps || 1;
  el("progress").value = job.completed_steps || 0;
  const legacyProbe = job.model === "base" && !job.control_fps;
  el("progress").hidden = legacyProbe;
  el("job-steps").textContent = legacyProbe
    ? "基础模型 · 单次推理"
    : job.completed_steps + " / " + job.steps + " 步" +
      (job.control_fps ? ` · ${(job.completed_steps / job.control_fps).toFixed(2)} 秒仿真时间` : "");
  el("delete-job").disabled = active(job) || deleting;
  const ms = Array.isArray(job.inference_ms)
    ? job.inference_ms.at(-1)
    : job.inference_ms;
  el("job-latency").textContent =
    ms == null ? "" : "上次推理 " + Number(ms).toFixed(0) + " ms";
  el("job-error").textContent = job.error || "";
  el("job-error").hidden = !job.error;
  el("stop").disabled = !active(job);
  el("report").hidden = !job.has_report;
  if (job.has_report) el("report").href = jobFile(job, "report.json");
  const download = el("job-download");
  download.hidden = !job.has_video;
  if (job.has_video) {
    download.href = jobFile(job, "replay.mp4");
    download.download = job.id + ".mp4";
  }
  const display = el("job-media");
  const mediaKey =
    job.id +
    (job.has_video
      ? "video"
      : job.has_preview
        ? "preview" + job.completed_steps
        : "empty");
  if (display.dataset.key !== mediaKey) {
    display.dataset.key = mediaKey;
    display.replaceChildren();
    const info = el("job-video-info");
    info.hidden = !job.video_resolution;
    if (job.video_resolution) info.textContent = "录像分辨率 · " + job.video_resolution.replace("x", " × ");
    if (job.has_video) {
      const video = node("video");
      video.onloadedmetadata = () => {
        if (video.parentElement === display && video.videoWidth && video.videoHeight) {
          info.textContent = `录像分辨率 · ${video.videoWidth} × ${video.videoHeight}`;
          info.hidden = false;
        }
      };
      video.src = jobFile(job, "replay.mp4");
      video.controls = true;
      video.playsInline = true;
      display.append(video);
    } else if (job.has_preview) {
      const img = node("img");
      img.alt = "推理画面";
      img.src = jobFile(job, "preview.jpg") + "?step=" + job.completed_steps;
      display.append(img);
    }
  }
}
export async function refreshJobs() {
  const ver = jobVersion;
  const history = await api("jobs");
  if (ver !== jobVersion) return;
  jobs = history;
  if (!jobs.some((j) => j.id === selected)) selected = jobs[0]?.id || "";
  renderJobs();
}
const modelPreference = "sim-workbench-selected-policy";

export async function openPolicy(preferredId, refreshPlacement = true) {
  if (refreshPlacement) openPlacement();
  const previous = el("model").value;
  const previousTask = models.find((m) => m.id === previous)?.default_task;
  const id = preferredId || previous || localStorage.getItem(modelPreference);
  const [entries] = await Promise.all([
    api(placementScene() ? "models?scene=" + encodeURIComponent(placementScene()) : "models"),
    loadJobLocations(),
  ]);
  models = entries;
  el("model").replaceChildren(
    ...models.map(
      (m) => new Option(m.label + (m.ready ? "" : " · 未就绪"), m.id),
    ),
  );
  const current = models.find((m) => m.id === id)
    || models.find((m) => m.ready && m.mode === "closed_loop_joint_targets_rad")
    || models.find((m) => m.ready) || models[0];
  el("model").value = current?.id || "";
  const task = el("policy-task").value;
  updateModel(previous !== current?.id || !task || task === previousTask);
  await refreshJobs();
}
setupPlacement(() => updateModel(false), () => openPolicy(undefined, false));
el("model").onchange = () => {
  localStorage.setItem(modelPreference, el("model").value);
  updateModel(true);
};
setupModelRegistry(async (id) => {
  localStorage.setItem(modelPreference, id);
  await openPolicy(id);
});
el("launch").onsubmit = (event) => {
  event.preventDefault();
  handle(async () => {
    if (launching) return;
    launching = true;
    updateModel(false);
    try {
      jobVersion++;
      const job = await api("jobs", {
        model: el("model").value,
        pose_id: el("policy-pose").value,
        ...placementRequest(),
        task: el("policy-task").value.trim(),
        ...(el("length-mode").value === "seconds"
          ? { duration_s: el("duration-s").valueAsNumber }
          : { steps: el("steps").valueAsNumber }),
        chunk_steps: el("chunk").valueAsNumber,
        location_id: jobLocationId(),
        video_resolution: videoSize.value,
        ...(el("rtc-enabled").checked
          ? { rtc_mode: "trained", rtc_prefix_steps: el("rtc-prefix-steps").valueAsNumber }
          : { rtc_mode: "off" }),
      });
      selected = job.id;
      notice();
      await refreshJobs();
    } finally {
      launching = false;
      updateModel(false);
    }
  })();
};
el("stop").onclick = handle(async () => {
  const job = jobs.find((j) => j.id === selected);
  if (!job || !active(job)) return;
  jobVersion++;
  el("stop").disabled = true;
  await api(jobPath(job) + "/cancel", {});
  await refreshJobs();
});

el("delete-job").onclick = handle(async () => {
  const job = jobs.find((j) => j.id === selected);
  if (!job || deleting || active(job)) return;
  if (!confirm(`删除评测「${job.task}」（${job.id}）及其录像和报告？`)) return;
  deleting = true;
  jobVersion++;
  renderJobs();
  try {
    await api(jobPath(job) + "/delete", {});
    jobVersion++;
    await refreshJobs();
    notice("评测记录已删除。");
  } finally {
    deleting = false;
    renderJobs();
  }
});
