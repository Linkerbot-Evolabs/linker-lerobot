import { api, el, node } from "./ui.js";

const jointNames = {
  thumb_cmc_pitch: "拇指俯仰",
  thumb_cmc_yaw: "拇指偏航",
  index_mcp_pitch: "食指",
  middle_mcp_pitch: "中指",
  ring_mcp_pitch: "无名指",
  pinky_mcp_pitch: "小指",
};
const degrees = (v) => (v * 180 / Math.PI).toFixed(1) + "°";
const interval = (bounds) => bounds
  ? (bounds[0] === bounds[1] ? degrees(bounds[0]) : degrees(bounds[0]) + " ～ " + degrees(bounds[1]))
  : "未下发";
let currentView = "";

function summarize(motion) {
  const controlled = Object.entries(motion).filter(([, joint]) => joint.control === "policy");
  const sides = [];
  for (const [key, label] of [["right_hand.", "右手"], ["left_hand.", "左手"]]) {
    const count = controlled.filter(([name]) => name.startsWith(key)).length;
    if (count) sides.push(label + "策略 " + count + " 轴");
  }
  const joints = controlled.length ? controlled.map(([, joint]) => joint) : Object.values(motion);
  const peak = Math.max(...joints.map((joint) => joint.max_measured_excursion_rad));
  return (sides.join("、") || "双手保持目标") + "，实测最大位移 " + degrees(peak);
}

function handTable(side, motion) {
  const table = node("table");
  table.append(node("caption", side === "right" ? "右手 O6" : "左手 O6"));
  const head = table.createTHead().insertRow();
  for (const label of ["关节", "控制", "初始角", "目标范围", "实测范围", "最大位移"]) {
    const th = node("th", label);
    th.scope = "col";
    head.append(th);
  }
  const body = table.createTBody();
  for (const [key, label] of Object.entries(jointNames)) {
    const item = motion[side + "_hand." + key + ".pos"];
    if (!item) continue;
    const row = body.insertRow();
    row.insertCell().textContent = label;
    row.insertCell().textContent = item.control === "policy" ? "策略" : "保持";
    row.insertCell().textContent = degrees(item.initial_rad);
    row.insertCell().textContent = interval(item.applied_range_rad);
    row.insertCell().textContent = interval(item.measured_range_rad);
    row.insertCell().textContent = degrees(item.max_measured_excursion_rad);
  }
  return table;
}

export async function showFingerMotion(job) {
  const section = el("finger-motion");
  const container = el("finger-motion-stats");
  const summary = section.querySelector("summary");
  const view = job ? [job.id, job.status, job.finger_motion_steps, job.has_report].join("/") : "";
  section.hidden = !job;
  if (view === currentView) return;
  const keepTable = job && currentView.startsWith(job.id + "/") && container.querySelector("table");
  currentView = view;
  if (!job) return;
  const live = ["queued", "loading", "running"].includes(job.status);
  const title = "O6 手指运动 · ";
  if (!job.finger_motion_steps && !job.has_report) {
    summary.textContent = title + (live ? "等候关节反馈" : "无逐指记录");
    container.textContent = live ? "等待首个控制步的关节反馈。" : "此记录未采集逐指目标和反馈。";
    return;
  }
  if (!keepTable) {
    summary.textContent = title + "读取中";
    container.textContent = "正在读取关节反馈…";
  }
  try {
    const report = await api("jobs/" + encodeURIComponent(job.id) + (job.has_report ? "/report.json" : ""));
    if (view !== currentView) return;
    if (!report.finger_motion || !Object.keys(report.finger_motion).length) {
      summary.textContent = title + "无逐指记录";
      container.textContent = "此历史报告未记录逐指目标和反馈。";
      return;
    }
    const steps = report.simulated_control_steps ?? report.finger_motion_steps;
    if (steps === 0) {
      summary.textContent = title + "单次预测，无执行步";
      container.textContent = "本次仅计算预测，未向手指下发目标。";
      return;
    }
    summary.textContent = title + summarize(report.finger_motion);
    container.replaceChildren(
      node("p", `已采样 ${steps} 步。目标为限位后下发的关节角。实测范围含初始帧及每个控制步末的反馈，最大位移相对初始角。`, "hint"),
    );
    for (const side of ["right", "left"]) {
      const wrapper = node("div", undefined, "pose-values");
      wrapper.append(handTable(side, report.finger_motion));
      container.append(wrapper);
    }
  } catch (error) {
    if (view !== currentView) return;
    summary.textContent = title + "读取失败";
    container.textContent = "读取手指反馈失败：" + error.message;
    currentView = "";
  }
}
