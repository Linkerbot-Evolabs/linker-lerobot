import { api, cameraLabel, el, handle, node, notice, sceneInfo } from "./ui.js";

import { loadLocations, reviewLocationId } from "./locations.js";

let shownRoot = "";
let selectedName = "",
  episodes = [],
  clips = [],
  length = 0,
  revision = 0;
export function pauseReview() {
  for (const clip of clips) clip.video.pause();
  el("play").textContent = "播放";
}
function seek(time) {
  const target = Math.max(0, Math.min(time, length));
  for (const clip of clips) clip.video.currentTime = clip.start + target;
  displayTime(target);
}
function displayTime(time) {
  el("seek").value = time;
  el("play-time").value = time.toFixed(1) + " / " + length.toFixed(1) + " s";
}
function renderEpisode() {
  pauseReview();
  const episode = episodes.find(
    (ep) => String(ep.index) === el("episode").value,
  );
  el("play-controls").hidden = true;
  el("episode-videos").replaceChildren();
  el("episode-task").textContent = episode?.task || "暂无已保存回合。";
  el("episode-info").textContent = episode
    ? episode.frames + " 帧 · " + Number(episode.duration).toFixed(2) + " s"
    : "";
  clips = [];
  if (!episode) return;
  for (const [camera, clip] of Object.entries(episode.videos || {})) {
    const figure = node("figure");
    const video = node("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    video.onloadedmetadata = () => {
      video.currentTime = Number(clip.start);
    };
    video.onerror = () =>
      notice(
        "无法解码 " +
          cameraLabel(camera) +
          " 录像。请检查浏览器的 H.264 支持和媒体文件。",
      );
    video.src = clip.url + "#t=" + Number(clip.start) + "," + Number(clip.end);
    clips.push({ video, start: Number(clip.start), end: Number(clip.end) });
    figure.append(video, node("figcaption", cameraLabel(camera)));
    el("episode-videos").append(figure);
  }
  if (!clips.length) return;
  length = Math.min(...clips.map((clip) => clip.end - clip.start));
  el("seek").max = length;
  displayTime(0);
  const primary = clips[0];
  primary.video.ontimeupdate = () => {
    let time = primary.video.currentTime - primary.start;
    if (time >= length - 0.015 && !primary.video.paused) {
      pauseReview();
      time = length;
    }
    displayTime(Math.min(length, Math.max(0, time)));
  };
  primary.video.onended = () => {
    pauseReview();
    displayTime(length);
  };
  el("play-controls").hidden = false;
}
el("episode").onchange = renderEpisode;
el("seek").oninput = () => seek(Number(el("seek").value));
el("play").onclick = handle(async () => {
  if (!clips.length) return;
  if (!clips[0].video.paused) return pauseReview();
  const elapsed = clips[0].video.currentTime - clips[0].start;
  seek(elapsed >= length - 0.05 ? 0 : elapsed);
  try {
    await Promise.all(clips.map((c) => c.video.play()));
    el("play").textContent = "暂停";
  } catch (error) {
    pauseReview();
    throw error;
  }
});
async function selectDataset(name, root) {
  const gen = ++revision;
  selectedName = name;
  pauseReview();
  for (const button of el("datasets").querySelectorAll("button"))
    button.classList.toggle("selected", button.dataset.name === name);
  el("dataset-title").textContent = name || "回合回放";
  episodes = [];
  el("episode").replaceChildren();
  renderEpisode();
  if (!name) return;
  const loaded = await api(
    "datasets/" + encodeURIComponent(name) + "/episodes?" + new URLSearchParams({ location_id: root }),
  );
  if (gen !== revision || root !== reviewLocationId()) return;
  episodes = loaded;
  for (const ep of episodes)
    el("episode").append(new Option("回合 " + ep.index, ep.index));
  renderEpisode();
}
export async function openReview() {
  const gen = ++revision;
  await loadLocations();
  if (gen !== revision) return;
  const root = reviewLocationId();
  const list = el("datasets");
  if (shownRoot !== root) {
    selectedName = "";
    shownRoot = root;
    pauseReview();
    episodes = [];
    el("episode").replaceChildren();
    el("dataset-title").textContent = "回合回放";
    renderEpisode();
    list.replaceChildren();
  }
  const datasets = await api("datasets?" + new URLSearchParams({ location_id: root }));
  if (gen !== revision || root !== reviewLocationId()) return;
  list.replaceChildren();
  for (const d of datasets) {
    const button = node("button", undefined, "row");
    button.dataset.name = d.name;
    button.append(
      node("strong", d.name),
      node(
        "small",
        sceneInfo(d.scene).label + " · " + d.episodes + " 回合 · " + d.frames + " 帧 · " + d.fps + " FPS",
      ),
    );
    button.onclick = handle(() => selectDataset(d.name, root));
    list.append(button);
  }
  if (!datasets.length) list.append(node("p", "当前数据目录还没有回合。"));
  await selectDataset(
    datasets.some((d) => d.name === selectedName)
      ? selectedName
      : datasets[0]?.name || "",
    root,
  );
}
el("reload-data").onclick = handle(openReview);
