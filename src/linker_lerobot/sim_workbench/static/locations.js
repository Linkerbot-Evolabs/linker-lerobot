import { api, el, handle, node } from "./ui.js";

const roots = new Map();
const jobRoots = new Map();
let jobStorageKey, jobLoading;
let record = "", review = "", storageKey, loading, dialogArea;
let activeSession = {}, locked = false, writing = false, browseVersion = 0;
let reviewChanged = () => {}, rootChanged = () => {};

export const recordLocationId = () => activeSession.recording_location_id || record;
export const reviewLocationId = () => review || recordLocationId();
export const jobLocationId = () => el("job-location").value;

function chooseJob(id) {
  el("job-location").value = id;
  try { localStorage.setItem(jobStorageKey, id); } catch { /* Private window. */ }
}

function renderJobOptions() {
  el("job-location").replaceChildren(...Array.from(jobRoots, ([id, path]) => new Option(path, id)));
}

export async function loadJobLocations() {
  if (jobStorageKey) return;
  if (!jobLoading) jobLoading = api("job-locations").then(({ default_id, locations }) => {
    for (const loc of locations) jobRoots.set(loc.id, loc.path);
    jobStorageKey = "sim-job-location:" + jobRoots.get(default_id);
    let selected;
    try { selected = localStorage.getItem(jobStorageKey); } catch { /* Use default. */ }
    renderJobOptions();
    chooseJob(jobRoots.has(selected) ? selected : default_id);
    el("job-location").disabled = el("browse-job-location").disabled = false;
  }).finally(() => { jobLoading = null; });
  return jobLoading;
}

function remember() {
  try { localStorage.setItem(storageKey, JSON.stringify({ record, review })); } catch { /* Private window. */ }
}

function renderOptions() {
  const options = () => [...roots].map(([id, path]) => new Option(path, id));
  el("record-location").replaceChildren(...options());
  el("review-location").replaceChildren(new Option("跟随采集目录", ""), ...options());
}

export async function loadLocations() {
  if (storageKey) return;
  if (!loading) loading = api("data-locations").then(({ default_id, locations }) => {
    for (const loc of locations) roots.set(loc.id, loc.path);
    storageKey = "sim-data-locations:" + roots.get(default_id);
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(storageKey)) || {}; } catch { /* Use defaults. */ }
    record = roots.has(saved.record) ? saved.record : default_id;
    review = roots.has(saved.review) ? saved.review : "";
    renderOptions();
    rootChanged();
  }).finally(() => { loading = null; });
  return loading;
}

function choose(area, id) {
  if (area === "record" && (locked || activeSession.recording)) return;
  if (area === "record") record = id;
  else review = id;
  remember();
  rootChanged();
  reviewChanged();
}

export function renderLocations(session, busy) {
  const previousReview = reviewLocationId();
  activeSession = session;
  locked = busy;
  if (session.recording && session.recording_location_id && storageKey) {
    // A recording started in another browser is authoritative for every client.
    const id = session.recording_location_id;
    if (!roots.has(id) && session.dataset_path) {
      roots.set(id, session.dataset_path.slice(0, session.dataset_path.lastIndexOf("/")) || "/");
      renderOptions();
    }
  }
  const disableRecord = busy || !!session.recording;
  el("record-location").disabled = !storageKey || disableRecord;
  el("browse-record-location").disabled = disableRecord;
  el("review-location").disabled = !storageKey;
  el("record-location").value = recordLocationId();
  el("review-location").value = review;
  const path = roots.get(recordLocationId());
  const name = el("dataset-name").value.trim();
  const destination = session.recording && session.dataset_path
    ? session.dataset_path : path && name ? path.replace(/\/$/, "") + "/" + name : path || "";
  if (el("record-dataset-path").textContent !== destination)
    el("record-dataset-path").textContent = destination;
  const parent = roots.get(reviewLocationId()) || "";
  if (el("review-root-path").textContent !== parent) el("review-root-path").textContent = parent;
  if (disableRecord && dialogArea === "record" && el("location-dialog").open)
    el("location-dialog").close();
  if (previousReview !== reviewLocationId()) reviewChanged();
}

function dialogError(message = "") {
  el("location-error").textContent = message;
  el("location-error").hidden = !message;
}

async function browse(path) {
  const version = ++browseVersion;
  const list = el("location-directories");
  dialogError();
  el("location-path").value = path;
  el("location-parent").disabled = true;
  el("location-current-dir").textContent = "";
  list.replaceChildren(node("p", "正在读取目录…", "subtle"));
  try {
    const apiRoot = dialogArea === "job" ? "job-locations" : "data-locations";
    const result = await api(apiRoot + "/browse?" + new URLSearchParams({ path }));
    if (version !== browseVersion) return;
    el("location-path").value = result.path;
    el("location-current-dir").textContent = result.path;
    const back = el("location-parent");
    back.disabled = !result.parent;
    back.onclick = () => browse(result.parent);
    list.replaceChildren(...result.directories.map((entry) => {
      const btn = node("button", entry.name + "/");
      btn.type = "button";
      btn.dataset.path = entry.path;
      btn.onclick = () => browse(entry.path);
      return btn;
    }));
    if (!list.children.length) list.append(node("p", "此目录没有子目录。", "subtle"));
  } catch (error) {
    if (version === browseVersion) {
      list.replaceChildren();
      dialogError(error.message);
    }
  }
}

async function openDialog(area) {
  if (area === "job") await loadJobLocations();
  else await loadLocations();
  if (area === "record" && (locked || activeSession.recording)) return;
  dialogArea = area;
  el("location-dialog-title").textContent = {
    record: "选择采集保存根目录", review: "选择回放根目录", job: "选择推理结果保存根目录",
  }[area];
  el("location-dialog").showModal();
  const paths = { job: jobRoots.get(jobLocationId()), record: roots.get(recordLocationId()), review: roots.get(reviewLocationId()) };
  await browse(paths[area]);
}

export function setupLocations(onRootChanged, onReviewChanged) {
  rootChanged = onRootChanged;
  reviewChanged = onReviewChanged;
  el("job-location").onchange = (event) => chooseJob(event.target.value);
  el("browse-job-location").onclick = handle(() => openDialog("job"));
  for (const area of ["record", "review"]) {
    el(area + "-location").onchange = (event) => choose(area, event.target.value);
    el("browse-" + area + "-location").onclick = handle(() => openDialog(area));
  }
  const dialog = el("location-dialog"), path = el("location-path"), submit = el("use-location");
  el("browse-location-path").onclick = () => browse(path.value.trim());
  path.oninput = () => { ++browseVersion; dialogError(); };
  el("close-location-dialog").onclick = () => dialog.close();
  dialog.onclose = () => { ++browseVersion; dialogArea = null; };
  el("location-form").onsubmit = async (event) => {
    event.preventDefault();
    if (writing || !path.reportValidity()) return;
    const area = dialogArea;
    const version = ++browseVersion;
    writing = true;
    submit.disabled = true;
    dialogError();
    try {
      const item = await api(area === "job" ? "job-locations" : "data-locations", { path: path.value.trim() });
      if (version !== browseVersion || !dialog.open) return;
      if (area === "job") {
        jobRoots.set(item.id, item.path);
        renderJobOptions();
        chooseJob(item.id);
      } else {
        roots.set(item.id, item.path);
        renderOptions();
        choose(area, item.id);
      }
      dialog.close();
    } catch (error) {
      if (version === browseVersion) dialogError(error.message);
    } finally {
      writing = false;
      submit.disabled = false;
    }
  };
}
