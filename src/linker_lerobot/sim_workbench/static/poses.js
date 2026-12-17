import { api, el, handle, node, notice } from "./ui.js";

const areas = ["record", "policy"];
let poses = [];
let snapshot = {};
let sessionBusy = false;
let pending = false;
let requestVersion = 0;
let editingArea = "record";

function renderList() {
  for (const area of areas) {
    const input = el(area + "-pose");
    const old = input.value;
    const options = [
      new Option("仿真默认姿态", "home"),
      new Option(
        area === "record" ? "当前姿态" : "实时会话当前姿态",
        "current",
      ),
      ...poses
        .filter((p) => p.id !== "home")
        .map((p) => new Option(p.name, p.id)),
    ];
    input.replaceChildren(...options);
    input.value = options.some((o) => o.value === old)
      ? old
      : area === "record"
        ? "current"
        : "home";
  }
  renderPoseControls(snapshot, sessionBusy);
  areas.forEach(renderPreview);
}

export async function refreshPoses() {
  const version = ++requestVersion;
  const list = await api("poses");
  if (version === requestVersion) {
    poses = list;
    renderList();
  }
}

function renderPreview(area) {
  const detail = el(area + "-pose-preview");
  const id = el(area + "-pose").value;
  const preset = poses.find((p) => p.id === id);
  const count = Object.keys(preset?.positions || {}).length;
  const hint = el(area + "-pose-hint");
  hint.hidden = !preset || !count || count >= 26;
  hint.textContent = hint.hidden
    ? ""
    : `此姿态指定 ${count} 个关节，其余关节使用仿真默认姿态。`;
  if (!detail.open) return;
  const container = detail.querySelector(".pose-values");
  const positions =
    id === "current"
      ? (snapshot.joints || []).map((j) => [j.name, j.value])
      : Object.entries(preset?.positions || {});
  if (!positions.length) {
    container.textContent =
      id === "home"
        ? "使用工作站预设的双臂与双手初始姿态。"
        : "连接仿真后可读取实测关节角。";
    return;
  }
  const table = node("table");
  table.setAttribute("aria-label", "关节角度（弧度）");
  for (const [name, value] of positions) {
    const row = table.insertRow();
    row.insertCell().textContent = name;
    row.insertCell().textContent = Number(value).toFixed(3) + " rad";
  }
  container.replaceChildren(table);
}

export function renderPoseControls(session, busy) {
  const previous = snapshot;
  snapshot = session;
  sessionBusy = busy;
  const idle =
    session.connected && !session.recording && !session.motion && !busy;
  el("apply-pose").disabled = !idle || el("record-pose").value === "current";
  el("record-pose").disabled = !!(session.recording || busy);
  el("record-manage-poses").disabled = !!(session.recording || busy);
  el("save-current-pose").disabled = pending || !idle;
  el("save-current-pose").title = idle
    ? ""
    : "连接仿真并结束录制或示范后，可保存实测关节角。";
  el("import-pose").disabled = pending || !el("pose-file").files.length;
  el("close-pose-dialog").disabled = pending;
  const liveOption = el("policy-pose").querySelector('option[value="current"]');
  if (liveOption) liveOption.disabled = !session.connected;
  el("policy-pose").setCustomValidity(
    el("policy-pose").value === "current" && !session.connected
      ? "请连接仿真以使用实时姿态，或选择已保存的姿态。"
      : "",
  );
  if (session !== previous) {
    for (const area of areas) {
      if (el(area + "-pose").value === "current") renderPreview(area);
    }
  }
}

export function setupPoses(command) {
  const dialog = el("pose-dialog");
  const form = el("pose-form");
  const errorBox = el("pose-error");
  for (const area of areas) {
    el(area + "-pose").onchange = () => {
      renderPoseControls(snapshot, sessionBusy);
      renderPreview(area);
    };
    el(area + "-pose-preview").ontoggle = () => renderPreview(area);
    el(area + "-manage-poses").onclick = () => {
      editingArea = area;
      form.reset();
      errorBox.hidden = true;
      renderPoseControls(snapshot, sessionBusy);
      dialog.showModal();
    };
  }
  el("apply-pose").onclick = handle(() =>
    command("apply_pose", { pose_id: el("record-pose").value }),
  );
  el("close-pose-dialog").onclick = () => dialog.close();
  dialog.addEventListener("cancel", (event) => {
    if (pending) event.preventDefault();
  });
  el("pose-file").onchange = () => {
    const file = el("pose-file").files[0];
    if (file && !el("pose-name").value.trim())
      el("pose-name").value = file.name.replace(/\.json$/i, "");
    renderPoseControls(snapshot, sessionBusy);
  };
  form.onsubmit = async (event) => {
    event.preventDefault();
    if (pending || !event.submitter || event.submitter.disabled) return;
    const source = event.submitter.value;
    const name = el("pose-name").value.trim();
    errorBox.hidden = true;
    pending = true;
    renderPoseControls(snapshot, sessionBusy);
    try {
      const body = { name, source };
      if (source === "file")
        body.document = JSON.parse(await el("pose-file").files[0].text());
      const registered = await api("poses", body);
      // A GET that began before this save must not replace the new entry.
      ++requestVersion;
      poses = [...poses.filter((p) => p.id !== registered.id), registered];
      renderList();
      const selector = el(editingArea + "-pose");
      selector.value = registered.id;
      selector.dispatchEvent(new Event("change"));
      dialog.close();
      notice("已保存并选中姿态「" + registered.name + "」。");
    } catch (error) {
      errorBox.textContent = error.message;
      errorBox.hidden = false;
    } finally {
      pending = false;
      renderPoseControls(snapshot, sessionBusy);
    }
  };
}
