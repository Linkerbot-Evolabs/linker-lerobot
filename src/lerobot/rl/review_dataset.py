"""Interactive dataset review tool (pygame).

Browse the raw success/near_success/failure datasets episode by episode, mark
episodes to delete or move to another scene, and calibrate the ROI crop — all
without touching the raw data. Decisions are written to a manifest that
`preprocess_dataset.py` consumes when building the training set.

We use pygame (not cv2.imshow / cv2.selectROI): this machine's OpenCV likely has
no highgui build, which is why the rest of the repo renders with pygame too.

Launch:
    python -m lerobot.rl.review_dataset \
        --root data/push_lego_raw \
        --repo_id your-org/so101_push_lego

Keys:
    1 / 2 / 3    switch scene (success / near_success / failure)
    n / p        next / previous episode
    left/right   previous / next frame (when paused)
    space        play / pause looping playback
    d            toggle DELETE mark on current episode
    m then 1/2/3 MOVE current episode to that scene (Esc cancels)
    u            clear decision (back to keep)
    mouse drag   draw ROI box on the frame
    [ / ]        resize side -/+ (default 128)
    s            save review_decisions.json + roi.json now
    q / Esc      quit (auto-saves)

Outputs (in --root):
    review_decisions.json   {scene: {ep_index: keep|delete|move:<scene>}}
    roi.json                {crop_params_dict: {key: [top,left,h,w]}, resize_size: [H,W]}
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pygame

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CATS = ["success", "near_success", "failure"]
CAT_KEYS = {pygame.K_1: "success", pygame.K_2: "near_success", pygame.K_3: "failure"}
CAT_COLORS = {"success": (60, 200, 90), "near_success": (70, 170, 230), "failure": (230, 90, 80)}


def _to_hwc_uint8(img_chw_float) -> np.ndarray:
    """dataset frame (CHW float[0,1] torch) -> HWC uint8 RGB numpy."""
    arr = img_chw_float.numpy() if hasattr(img_chw_float, "numpy") else np.asarray(img_chw_float)
    arr = np.transpose(arr, (1, 2, 0))
    return (arr * 255.0).clip(0, 255).astype(np.uint8)


class Scene:
    """One category dataset, loaded lazily."""

    def __init__(self, root: Path, repo_id: str, cat: str):
        self.cat = cat
        self.dir = root / cat
        self.repo_id = f"{repo_id}_{cat}"
        self.ds = None
        self.n_ep = 0
        if self.dir.is_dir():
            try:
                self.ds = LeRobotDataset(self.repo_id, root=self.dir)
                self.n_ep = self.ds.meta.total_episodes
            except Exception as e:
                print(f"[{cat}] failed to load: {e}")

    @property
    def image_key(self) -> str:
        return self.ds.meta.camera_keys[0]

    def episode_frames(self, ep: int) -> list[np.ndarray]:
        """Decode all frames of an episode into HWC uint8 RGB (prefetched)."""
        info = self.ds.meta.episodes[ep]
        g0, g1 = int(info["dataset_from_index"]), int(info["dataset_to_index"])
        key = self.image_key
        return [_to_hwc_uint8(self.ds[gi][key]) for gi in range(g0, g1)]


class Reviewer:
    def __init__(self, root: Path, repo_id: str):
        self.root = root
        self.scenes = {c: Scene(root, repo_id, c) for c in CATS}
        # decisions[cat][ep] = "keep" | "delete" | "move:<cat>"
        self.decisions = {c: {} for c in CATS}
        self.decisions_path = root / "review_decisions.json"
        self.roi_path = root / "roi.json"
        self._load_state()

        self.cat = next((c for c in CATS if self.scenes[c].n_ep > 0), "success")
        self.ep = 0
        self.frame = 0
        self.playing = True
        self.move_mode = False
        self.frames_cache: list[np.ndarray] = []
        self.status_msg = ""

        # ROI state (crop is [top,left,height,width] in source-image pixels)
        self.roi = None  # (top, left, h, w)
        self.resize = 128
        self._load_roi()
        self.drag_start = None  # (x,y) in image pixels while dragging
        self.drag_cur = None

        pygame.init()
        pygame.display.set_caption("Dataset Review")
        self.font = pygame.font.SysFont("monospace", 16)
        self.big = pygame.font.SysFont("monospace", 20, bold=True)
        self.screen = pygame.display.set_mode((1000, 640))
        self.clock = pygame.time.Clock()
        self._load_episode()

    # ---------- persistence ----------
    def _load_state(self):
        if self.decisions_path.is_file():
            try:
                data = json.loads(self.decisions_path.read_text())
                for c in CATS:
                    self.decisions[c] = {int(k): v for k, v in data.get(c, {}).items()}
                print(f"Loaded decisions from {self.decisions_path}")
            except Exception as e:
                print(f"Could not read decisions: {e}")

    def _load_roi(self):
        if self.roi_path.is_file():
            try:
                data = json.loads(self.roi_path.read_text())
                cpd = data.get("crop_params_dict", {})
                if cpd:
                    top, left, h, w = next(iter(cpd.values()))
                    self.roi = (int(top), int(left), int(h), int(w))
                rs = data.get("resize_size")
                if rs:
                    self.resize = int(rs[0])
                print(f"Loaded ROI from {self.roi_path}")
            except Exception as e:
                print(f"Could not read roi.json: {e}")

    def save(self):
        out = {c: {str(k): v for k, v in self.decisions[c].items() if v != "keep"} for c in CATS}
        self.decisions_path.write_text(json.dumps(out, indent=2) + "\n")
        if self.roi is not None:
            key = self.scenes[self.cat].image_key if self.scenes[self.cat].ds else "observation.images.top"
            top, left, h, w = self.roi
            roi_out = {"crop_params_dict": {key: [top, left, h, w]}, "resize_size": [self.resize, self.resize]}
            self.roi_path.write_text(json.dumps(roi_out, indent=2) + "\n")
        self.status_msg = f"saved -> {self.decisions_path.name}, {self.roi_path.name}"

    # ---------- navigation ----------
    def _cur_scene(self) -> Scene:
        return self.scenes[self.cat]

    def _load_episode(self):
        sc = self._cur_scene()
        self.frame = 0
        self.frames_cache = []
        if sc.ds is None or sc.n_ep == 0:
            return
        self.ep = max(0, min(self.ep, sc.n_ep - 1))
        try:
            self.frames_cache = sc.episode_frames(self.ep)
        except Exception as e:
            self.status_msg = f"decode error: {e}"

    def switch_cat(self, cat: str):
        if cat == self.cat:
            return
        self.cat = cat
        self.ep = 0
        self._load_episode()
        self.status_msg = f"scene -> {cat}"

    def change_ep(self, delta: int):
        sc = self._cur_scene()
        if sc.n_ep == 0:
            return
        self.ep = (self.ep + delta) % sc.n_ep
        self._load_episode()

    def _decision(self) -> str:
        return self.decisions[self.cat].get(self.ep, "keep")

    def set_decision(self, val: str):
        if val == "keep":
            self.decisions[self.cat].pop(self.ep, None)
        else:
            self.decisions[self.cat][self.ep] = val
        self.status_msg = f"{self.cat} ep{self.ep} -> {val}"

    # ---------- ROI ----------
    def _img_rect_on_screen(self, img_w, img_h):
        """Fit the image into the top-left display area, return (ox,oy,scale)."""
        max_w, max_h = 760, 560
        scale = min(max_w / img_w, max_h / img_h)
        return 10, 10, scale

    def _screen_to_img(self, sx, sy, ox, oy, scale):
        return int((sx - ox) / scale), int((sy - oy) / scale)

    # ---------- rendering ----------
    def _draw_text(self, lines, x, y, font=None, color=(230, 230, 230)):
        font = font or self.font
        for i, ln in enumerate(lines):
            self.screen.blit(font.render(ln, True, color), (x, y + i * (font.get_height() + 2)))

    def render(self):
        self.screen.fill((25, 25, 28))
        sc = self._cur_scene()

        if self.frames_cache:
            img = self.frames_cache[self.frame % len(self.frames_cache)]
            ih, iw = img.shape[:2]
            ox, oy, scale = self._img_rect_on_screen(iw, ih)
            surf = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
            surf = pygame.transform.smoothscale(surf, (int(iw * scale), int(ih * scale)))
            self.screen.blit(surf, (ox, oy))

            # ROI overlay (during drag show live box, else saved roi)
            roi = self._live_roi() or self.roi
            if roi is not None:
                top, left, h, w = roi
                pygame.draw.rect(
                    self.screen, (255, 220, 40),
                    pygame.Rect(ox + left * scale, oy + top * scale, w * scale, h * scale), 2,
                )
                self._draw_crop_preview(img, roi)
        else:
            self._draw_text(["(no episodes in this scene)"], 20, 20, self.big)

        self._draw_hud(sc)
        pygame.display.flip()

    def _draw_crop_preview(self, img, roi):
        top, left, h, w = roi
        if h <= 0 or w <= 0:
            return
        crop = img[max(0, top):top + h, max(0, left):left + w]
        if crop.size == 0:
            return
        surf = pygame.surfarray.make_surface(np.transpose(crop, (1, 0, 2)))
        surf = pygame.transform.smoothscale(surf, (128, 128))
        px, py = 800, 360
        self.screen.blit(surf, (px, py))
        self._draw_text([f"crop+resize {self.resize}x{self.resize}"], px, py - 20)
        pygame.draw.rect(self.screen, (120, 120, 120), pygame.Rect(px, py, 128, 128), 1)

    def _draw_hud(self, sc: Scene):
        x = 800
        dec = self._decision()
        dec_color = (255, 210, 60) if dec != "keep" else (180, 180, 180)
        counts = []
        for c in CATS:
            d = self.decisions[c]
            dele = sum(1 for v in d.values() if v == "delete")
            mov = sum(1 for v in d.values() if str(v).startswith("move"))
            counts.append(f"{c[:4]}: n={self.scenes[c].n_ep} del={dele} mv={mov}")

        self._draw_text([f"SCENE: {self.cat}"], x, 12, self.big, CAT_COLORS[self.cat])
        self._draw_text([
            f"episode {self.ep + 1}/{sc.n_ep}" if sc.n_ep else "episode -/-",
            f"frame {self.frame % max(1, len(self.frames_cache)) + 1}/{len(self.frames_cache)}",
            "playing" if self.playing else "paused",
        ], x, 44)
        self._draw_text([f"decision: {dec}"], x, 112, self.font, dec_color)
        roi_txt = f"ROI [t,l,h,w]={list(self.roi)}" if self.roi else "ROI: none"
        self._draw_text([roi_txt, f"resize: {self.resize}"], x, 140)
        self._draw_text(["--- decisions ---", *counts], x, 190)
        if self.move_mode:
            self._draw_text(["MOVE: press 1/2/3", "(Esc cancel)"], x, 280, self.font, (255, 210, 60))
        if self.status_msg:
            self._draw_text([self.status_msg], 10, 610, self.font, (150, 220, 150))

        help_lines = [
            "1/2/3 scene  n/p ep  <-/-> frame  space play",
            "d delete  m+1/2/3 move  u keep  drag=ROI  [ ] resize  s save  q quit",
        ]
        self._draw_text(help_lines, 10, 578, self.font, (140, 140, 150))

    def _live_roi(self):
        if self.drag_start and self.drag_cur:
            x0, y0 = self.drag_start
            x1, y1 = self.drag_cur
            top, left = min(y0, y1), min(x0, x1)
            h, w = abs(y1 - y0), abs(x1 - x0)
            return (top, left, h, w)
        return None

    # ---------- events ----------
    def handle_event(self, e):
        if e.type == pygame.QUIT:
            return False
        if e.type == pygame.KEYDOWN:
            if self.move_mode:
                if e.key in CAT_KEYS:
                    self.set_decision(f"move:{CAT_KEYS[e.key]}")
                self.move_mode = False
                return True
            if e.key in (pygame.K_q, pygame.K_ESCAPE):
                return False
            elif e.key in CAT_KEYS:
                self.switch_cat(CAT_KEYS[e.key])
            elif e.key == pygame.K_n:
                self.change_ep(1)
            elif e.key == pygame.K_p:
                self.change_ep(-1)
            elif e.key == pygame.K_SPACE:
                self.playing = not self.playing
            elif e.key == pygame.K_RIGHT:
                self.playing = False
                if self.frames_cache:
                    self.frame = (self.frame + 1) % len(self.frames_cache)
            elif e.key == pygame.K_LEFT:
                self.playing = False
                if self.frames_cache:
                    self.frame = (self.frame - 1) % len(self.frames_cache)
            elif e.key == pygame.K_d:
                self.set_decision("keep" if self._decision() == "delete" else "delete")
            elif e.key == pygame.K_u:
                self.set_decision("keep")
            elif e.key == pygame.K_m:
                self.move_mode = True
            elif e.key == pygame.K_LEFTBRACKET:
                self.resize = max(8, self.resize - 8)
            elif e.key == pygame.K_RIGHTBRACKET:
                self.resize = self.resize + 8
            elif e.key == pygame.K_s:
                self.save()
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            self._mouse_to_img(e.pos, start=True)
        elif e.type == pygame.MOUSEMOTION and self.drag_start:
            self._mouse_to_img(e.pos, start=False)
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.drag_start:
            self._mouse_to_img(e.pos, start=False)
            live = self._live_roi()
            if live and live[2] > 4 and live[3] > 4:
                self.roi = live
                self.status_msg = f"ROI set [t,l,h,w]={list(self.roi)}"
            self.drag_start = self.drag_cur = None
        return True

    def _mouse_to_img(self, pos, start: bool):
        if not self.frames_cache:
            return
        img = self.frames_cache[self.frame % len(self.frames_cache)]
        ih, iw = img.shape[:2]
        ox, oy, scale = self._img_rect_on_screen(iw, ih)
        ix, iy = self._screen_to_img(pos[0], pos[1], ox, oy, scale)
        ix = max(0, min(iw - 1, ix))
        iy = max(0, min(ih - 1, iy))
        if start:
            self.drag_start = (ix, iy)
        self.drag_cur = (ix, iy)

    def run(self):
        running = True
        while running:
            for e in pygame.event.get():
                running = self.handle_event(e)
                if not running:
                    break
            if self.playing and self.frames_cache:
                self.frame = (self.frame + 1) % len(self.frames_cache)
            self.render()
            self.clock.tick(20)  # playback fps
        self.save()
        pygame.quit()
        print("Saved and exited.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="Base dir holding <cat>/ datasets")
    ap.add_argument("--repo_id", required=True, help="Base repo id (categories append _success etc.)")
    args = ap.parse_args()
    Reviewer(Path(args.root).expanduser(), args.repo_id).run()


if __name__ == "__main__":
    main()
