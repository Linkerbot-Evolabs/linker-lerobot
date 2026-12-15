"""Serve the MuJoCo simulator, demonstration datasets and isolated policy workers."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from aiohttp import web

from linker_lerobot.robots.dual_o6_scene import BOX_SCENES

from .config import WorkbenchConfig

STATIC = Path(__file__).parent / "static"
LOG = logging.getLogger(__name__)


@web.middleware
async def api_errors(request, handler):
    try:
        if request.method == "POST":
            origin = request.headers.get("Origin")
            if origin and origin != str(request.url.origin()):
                return web.json_response({"error": "Cross-origin command"}, status=403)
            if request.content_type != "application/json":
                return web.json_response({"error": "Expected application/json"}, status=415)
        return await handler(request)
    except (FileNotFoundError, KeyError) as exc:
        return web.json_response({"error": str(exc)}, status=404)
    except (ValueError, TypeError) as exc:
        return web.json_response({"error": str(exc)}, status=400)
    except RuntimeError as exc:
        return web.json_response({"error": str(exc)}, status=409)
    except web.HTTPException:
        raise
    except Exception as exc:
        LOG.exception("Workbench request failed")
        return web.json_response({"error": str(exc)}, status=500)


async def payload(request):
    data = await request.json()
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def create_app(config, *, public_prefix="", station_snapshot=None):
    from .data_locations import DataLocations, ReviewLocations
    from .placement import EvaluationPlacement
    from .policy_jobs import PolicyJobs
    from .poses import PoseStore, current_pose
    from .review import episode_video, list_datasets, list_episodes
    from .session import SimSession

    config.data_root.mkdir(parents=True, exist_ok=True)
    config.output_root.mkdir(parents=True, exist_ok=True)
    locations = (
        DataLocations(config.data_root, config.output_root)
        if station_snapshot is None
        else ReviewLocations(config.data_root, config.output_root, config.history_roots)
    )
    session = (
        None
        if station_snapshot is not None
        else SimSession(
            config.urdf,
            config.data_root,
            workcell=config.workcell,
            fps=config.fps,
            width=config.width,
            height=config.height,
            scene=config.scene,
        )
    )
    snapshot = station_snapshot if station_snapshot is not None else session.snapshot
    placement = EvaluationPlacement(config.urdf, workcell=config.workcell)
    poses = PoseStore(config.output_root, config.urdf, workcell=config.workcell)
    jobs = PolicyJobs(
        output_root=config.output_root,
        urdf=config.urdf,
        workcell=config.workcell,
        base_checkpoint=config.base_checkpoint,
        tuned_checkpoint=config.tuned_checkpoint,
        tokenizer=config.tokenizer,
        dataset_info=config.dataset_info,
        scene=config.scene,
        configured_models=config.models,
        history_roots=config.history_roots,
    )
    app = web.Application(middlewares=[api_errors], client_max_size=65536)
    routes = web.RouteTableDef()

    # Relative JS imports inherit the release path, so a fresh HTML page also
    # refreshes transitive modules even if a browser cached an older release.
    assets = hashlib.sha256()
    for asset in sorted(STATIC.iterdir()):
        if asset.is_file():
            assets.update(asset.name.encode())
            assets.update(asset.read_bytes())
    static_prefix = f"/ui/{assets.hexdigest()[:16]}"
    index_html = (STATIC / "index.html").read_text().replace("/static/", f"{public_prefix}{static_prefix}/")
    if public_prefix:
        index_html = index_html.replace(
            '<html lang="zh-CN">', f'<html lang="zh-CN" data-mount="{public_prefix}">'
        )

    @routes.get("/")
    @routes.get("/static/index.html")
    @routes.get(static_prefix + "/index.html")
    async def index(request):
        return web.Response(text=index_html, content_type="text/html", headers={"Cache-Control": "no-store"})

    @routes.get("/api/environment")
    async def environment(request):
        result = await asyncio.to_thread(config.environment)
        result["scene"] = snapshot()["scene"]
        return web.json_response(result)

    @routes.get("/api/session")
    async def state(request):
        return web.json_response(snapshot())

    location_stores = {"data-locations": locations, "job-locations": jobs.locations}

    @routes.get("/api/{store:data-locations|job-locations}")
    async def data_locations(request):
        store = location_stores[request.match_info["store"]]
        return web.json_response(await asyncio.to_thread(store.list))

    @routes.post("/api/{store:data-locations|job-locations}")
    async def add_location(request):
        args = await payload(request)
        store = location_stores[request.match_info["store"]]
        location = await asyncio.to_thread(store.register, args.get("path"))
        return web.json_response(location, status=201)

    @routes.get("/api/{store:data-locations|job-locations}/browse")
    async def browse_locations(request):
        store = location_stores[request.match_info["store"]]
        return web.json_response(await asyncio.to_thread(store.browse, request.query.get("path")))

    def resolve_pose(pose_id):
        return current_pose(snapshot()) if pose_id == "current" else poses.get(pose_id)

    @routes.get("/api/poses")
    async def list_poses(request):
        return web.json_response(await asyncio.to_thread(poses.list))

    @routes.post("/api/poses")
    async def save_pose(request):
        args = await payload(request)
        source = args.get("source")
        if source == "current":
            document = current_pose(snapshot())
        elif source == "file":
            document = args.get("document")
        else:
            raise ValueError("请选择当前姿态或 JSON 文件")
        pose = await asyncio.to_thread(poses.add, args.get("name"), document)
        return web.json_response(pose, status=201)

    @routes.post(
        "/api/session/{name:connect|disconnect|select_scene|reset|apply_pose|jog|set_jog_speed|nudge|hand|record|save|discard|push|pick_place}"
    )
    async def command(request):
        name = request.match_info["name"]
        args = await payload(request)
        if name == "record":
            location_id = args.get("location_id", "default")
            args["data_root"] = await asyncio.to_thread(locations.resolve, location_id)
        if name in ("apply_pose", "record"):
            pose_id = args.pop("pose_id", None)
            if name == "apply_pose":
                args["positions"] = (await asyncio.to_thread(resolve_pose, pose_id))["positions"]
            elif pose_id not in (None, "current"):
                args["initial_positions"] = (await asyncio.to_thread(poses.get, pose_id))["positions"]
        result = await asyncio.to_thread(session.command, name, **args)
        return web.json_response(result)

    @routes.post("/api/session/{name:pick_object|drag_object|release_object}")
    async def edit_object(request):
        result = await asyncio.to_thread(
            session.command, request.match_info["name"], **await payload(request)
        )
        return web.json_response(result)

    @routes.get("/api/cameras/{camera}.jpg")
    async def camera(request):
        image, frame_id = await asyncio.to_thread(
            session.camera_frame,
            request.match_info["camera"],
            request.query.get("size", "capture"),
            editable=request.query.get("editable") == "1",
        )
        # Pixels can be identical across many physics ticks; picking still needs the latest qpos.
        tag = hashlib.sha256(image).hexdigest()
        headers = {"Cache-Control": "no-store", "ETag": f'"{tag}"'}
        if frame_id:
            headers["X-Frame-Id"] = frame_id
        if any(etag.value in (tag, "*") for etag in request.if_none_match or ()):
            return web.Response(status=304, headers=headers)
        return web.Response(body=image, content_type="image/jpeg", headers=headers)

    @routes.get("/api/datasets")
    async def datasets(request):
        root = await asyncio.to_thread(locations.resolve, request.query.get("location_id"))
        return web.json_response(await asyncio.to_thread(list_datasets, root))

    @routes.get("/api/datasets/{dataset}/episodes")
    async def episodes(request):
        dataset = request.match_info["dataset"]
        location_id = request.query.get("location_id", "default")
        root = await asyncio.to_thread(locations.resolve, location_id)
        rows = await asyncio.to_thread(list_episodes, root, dataset)
        for row in rows:
            for camera, clip in row["videos"].items():
                clip["url"] = public_prefix + str(
                    app.router["episode-video"]
                    .url_for(dataset=dataset, episode=str(row["index"]), camera=camera)
                    .with_query(location_id=location_id)
                )
        return web.json_response(rows)

    @routes.get("/api/datasets/{dataset}/episodes/{episode:[0-9]+}/{camera}.mp4", name="episode-video")
    async def video(request):
        args = request.match_info
        root = await asyncio.to_thread(locations.resolve, request.query.get("location_id"))
        file, _, _ = await asyncio.to_thread(
            episode_video, root, args["dataset"], int(args["episode"]), args["camera"]
        )
        return web.FileResponse(file)

    def placement_image(frame):
        image, frame_id, scene, xy = frame
        return web.Response(
            body=image,
            content_type="image/jpeg",
            headers={
                "Cache-Control": "no-store",
                "X-Placement-Id": frame_id,
                "X-Scene": scene,
                "X-Ball-XY": json.dumps(xy),
            },
        )

    @routes.post("/api/placement/preview")
    async def preview_layout(request):
        args = await payload(request)
        live = snapshot()
        scene = args.get("scene")
        pose = await asyncio.to_thread(resolve_pose, args.get("pose_id", "home"))
        frame = await placement.run(
            placement.preview,
            scene or live["scene"],
            pose,
            live["object_positions"] if scene is None else {},
            args.get("previous"),
        )
        return placement_image(frame)

    @routes.post("/api/placement/drag")
    async def drag_ball(request):
        args = await payload(request)
        return placement_image(
            await placement.run(placement.drag, args.get("frame_id"), args.get("origin"), args.get("target"))
        )

    @routes.get("/api/models")
    async def models(request):
        return web.json_response(
            await asyncio.to_thread(jobs.models, request.query.get("scene") or snapshot()["scene"])
        )

    @routes.post("/api/models")
    async def add_model(request):
        return web.json_response(
            await asyncio.to_thread(jobs.add_model, **await payload(request)), status=201
        )

    @routes.post("/api/jobs")
    async def start(request):
        args = await payload(request)
        pose_id = args.pop("pose_id", None)
        placement_id = args.pop("placement_id", None)
        if placement_id is not None:
            args.update(await placement.run(placement.snapshot, placement_id))
        else:
            args["initial_pose"] = (
                await asyncio.to_thread(resolve_pose, pose_id) if pose_id is not None else None
            )
            live = snapshot()
            args["object_positions"] = live["object_positions"]
            args["scene"] = live["scene"]
        return web.json_response(await asyncio.to_thread(jobs.start, **args), status=201)

    @routes.get("/api/jobs")
    async def history(request):
        return web.json_response(await asyncio.to_thread(jobs.list))

    @routes.get("/api/jobs/{job}")
    async def status(request):
        return web.json_response(await asyncio.to_thread(jobs.get, request.match_info["job"]))

    @routes.post("/api/jobs/{job}/delete")
    async def delete(request):
        await asyncio.to_thread(jobs.delete, request.match_info["job"])
        return web.json_response({"deleted": request.match_info["job"]})

    @routes.post("/api/jobs/{job}/cancel")
    async def cancel(request):
        return web.json_response(await asyncio.to_thread(jobs.cancel, request.match_info["job"]))

    @routes.get("/api/jobs/{job}/{file:preview.jpg|replay.mp4|report.json}")
    async def artifact(request):
        file = await asyncio.to_thread(jobs.artifact, request.match_info["job"], request.match_info["file"])
        return web.FileResponse(file, headers={"Cache-Control": "no-store"})

    async def cleanup(app):
        try:
            await asyncio.to_thread(jobs.close)
        finally:
            try:
                await placement.close()
            finally:
                if session is not None:
                    await asyncio.to_thread(session.close)

    app.on_cleanup.append(cleanup)
    # The integrated station owns teleoperation, recording and episode review.
    standalone = {command, edit_object, camera}
    app.add_routes([r for r in routes if session is not None or r.handler not in standalone])
    app.router.add_static(static_prefix, STATIC)
    app.router.add_static("/static", STATIC)
    return app


def doctor(cfg):
    from tempfile import TemporaryDirectory, TemporaryFile

    import av

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from linker_lerobot.robots import DualO6Mujoco, DualO6MujocoConfig

    from .policy_jobs import PolicyJobs

    for root in (cfg.data_root, cfg.output_root):
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryFile(dir=root) as probe:
            probe.write(b"ok")
    report = cfg.environment()
    av.Codec("libx264", "w")
    report["dataset"] = LeRobotDataset.__name__
    robot = DualO6Mujoco(
        DualO6MujocoConfig(
            urdf_path=cfg.urdf, width=cfg.width, height=cfg.height, fps=cfg.fps, scene=cfg.scene,
            workcell=cfg.workcell,
        )
    )
    robot.connect()
    try:
        obs = robot.get_observation()
        report["rendered_cameras"] = {name: list(obs[name].shape) for name in robot.cameras}
        report["active_joints"] = len(robot.action_features)
        if robot.task_status is not None:
            report["task_status"] = robot.task_status
        robot.send_action({name: obs[name] for name in robot.action_features})
    finally:
        robot.disconnect()
    # Inspect model metadata without creating a job or opening an existing job store.
    with TemporaryDirectory() as temp:
        jobs = PolicyJobs(
            Path(temp),
            cfg.urdf,
            cfg.base_checkpoint,
            cfg.tuned_checkpoint,
            cfg.tokenizer,
            cfg.dataset_info,
            scene=cfg.scene,
            configured_models=cfg.models,
        )
        try:
            report["models"] = jobs.models()
        finally:
            jobs.close()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return cfg.scene in BOX_SCENES or all(m["ready"] for m in report["models"])


@contextmanager
def lock_workbench_roots(cfg):
    # A second writer must not resume a dataset or mark another server's live jobs interrupted.
    with ExitStack() as locks:
        for root in sorted({cfg.data_root, cfg.output_root}):
            root.mkdir(parents=True, exist_ok=True)
            lock = locks.enter_context((root / ".workbench.lock").open("a"))
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"工作台目录正在使用中：{root}") from None
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("doctor", "serve"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8876, type=int)
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    cfg = WorkbenchConfig.read(args.config)
    if args.command == "doctor":
        sys.exit(0 if doctor(cfg) else 1)
    with lock_workbench_roots(cfg):
        web.run_app(create_app(cfg), host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
