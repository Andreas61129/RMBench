# RMBench deploy adapter for sir_baseline (temporal_scene_graphs), Pattern B (client/server).
#
# This module is imported on BOTH sides of the socket split:
#   - Client (this RMBench conda env, script/eval_policy_client.py): imports the module (running
#     any top-level code) and calls eval()/... every sim step. get_model() is fetched but never
#     called here (see script/eval_policy_client.py:243/332) -- ModelClient is used instead.
#   - Server (sir_baseline's own env, script/policy_model_server.py): imports the module and
#     calls get_model(usr_args) once to build the real model object.
# So top-level imports MUST stay light (numpy/sys/os/json only) -- torch/sir_baseline only ever
# get imported inside get_model()'s body, which never executes client-side. See
# rmbench_onboarding.md Part 2.2 and RMBench/script/eval_policy_client.py for the confirmed
# contract this relies on.
import json
import os
import sys

import numpy as np

RMBENCH_CAMERAS = ("head_camera", "left_camera", "right_camera")


def _iter_named_cameras(cameras_obj):
    out = {}
    if getattr(cameras_obj, "collect_wrist_camera", False):
        out["left_camera"] = cameras_obj.left_camera
        out["right_camera"] = cameras_obj.right_camera
    for cam, name in zip(getattr(cameras_obj, "static_camera_list", []), getattr(cameras_obj, "static_camera_name", [])):
        out[name] = cam
    return out


def _raw_actor_segmentation(camera) -> np.ndarray:
    seg = np.asarray(camera.get_picture("Segmentation"))
    return seg[..., 1].astype(np.uint32)


def _raw_depth_mm(camera) -> np.ndarray:
    position = np.asarray(camera.get_picture("Position"))
    return (-position[..., 2] * 1000.0).clip(0, 65535).astype(np.uint16)


def _compute_bboxes(instance_map: np.ndarray) -> np.ndarray:
    rows = []
    for instance_id in np.unique(instance_map):
        if instance_id <= 0:
            continue
        ys, xs = np.where(instance_map == instance_id)
        if ys.size == 0:
            continue
        rows.append([int(instance_id), int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
    return np.asarray(rows, dtype=np.int32) if rows else np.zeros((0, 5), dtype=np.int32)


def _build_instance_id_to_name(task_env) -> dict:
    """Best-effort: SAPIEN scene actor enumeration -- see
    scripts/precompute_segdepth_rmbench.py's _build_instance_metadata docstring assumption 3 in
    the sir_baseline repo for the same technique/caveats."""
    out = {}
    scene = getattr(task_env, "scene", None)
    if scene is None:
        return out
    for actor in scene.get_all_actors():
        # SAPIEN 3.x Entity has no `.id`; `.per_scene_id` matches segmentation channel 1 (see
        # _raw_actor_segmentation above) -- see precompute_segdepth_rmbench.py's same fix.
        out[int(actor.per_scene_id)] = actor.name or ""
    return out


def encode_obs(observation):  # Post-process the RMBench observation dict from TASK_ENV.get_obs()
    images = {}
    for cam in RMBENCH_CAMERAS:
        cam_obs = observation.get("observation", {}).get(cam)
        if cam_obs is not None and "rgb" in cam_obs:
            images[cam] = np.asarray(cam_obs["rgb"])
    vector = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    return images, vector


def _log_graph_vs_truth(TASK_ENV, cam_name, camera, bboxes, depth_mm):
    """Debug-only: project each T-block's live ground-truth 3D position (TASK_ENV.T_block1/2,
    physics-engine pose) into this camera's image plane and compare to the segmentation-derived
    bbox center the graph actually uses -- quantifies how much the graph's perceived position
    diverges from ground truth, independent of the RGB denoiser question. Gated by env var so it
    never runs in normal eval.

    Also unprojects the graph's own bbox-center pixel back to a 3D world position using the
    depth recorded at that pixel, and reports the Euclidean distance (meters) to ground truth --
    a real spatial metric, not just pixel error (which conflates with depth/scale). Same
    unprojection convention validated earlier against segdepth.h5's own bbox-center+depth data:
    p_cam = K^-1 @ [px,py,1] * depth; p_world = R^T @ (p_cam - t).

    Note: bbox_coordinates is an axis-aligned box ([x1,y1,x2,y2,cx,cy], see
    datasets.py:_create_bbox_graph) -- it carries no orientation channel, so there is no
    corresponding angle/degree error to compute here. The graph representation itself doesn't
    encode object rotation.
    """
    truth_blocks = {}
    for attr in ("T_block1", "T_block2"):
        blk = getattr(TASK_ENV, attr, None)
        if blk is not None:
            truth_blocks[int(blk.actor.per_scene_id)] = (attr, blk.get_pose().p)
    if not truth_blocks:
        return
    intr = np.asarray(camera.get_intrinsic_matrix())
    extr = np.asarray(camera.get_extrinsic_matrix())
    R = extr[:3, :3]
    t = extr[:3, 3]
    intr_inv = np.linalg.inv(intr)
    depth_arr = np.asarray(depth_mm)
    H, W = depth_arr.shape
    for row in bboxes:
        iid = int(row[0])
        if iid not in truth_blocks:
            continue
        name, p_world_truth = truth_blocks[iid]
        p_h = np.array([p_world_truth[0], p_world_truth[1], p_world_truth[2], 1.0])
        p_cam = extr @ p_h if extr.shape[0] == 3 else (extr @ p_h)[:3]
        p_img = intr @ p_cam
        if abs(p_img[2]) < 1e-9:
            continue
        px, py = p_img[0] / p_img[2], p_img[1] / p_img[2]
        x1, y1, x2, y2 = row[1], row[2], row[3], row[4]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        pixel_err = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5

        cxi, cyi = int(round(cx)), int(round(cy))
        spatial_err = -1.0
        if 0 <= cyi < H and 0 <= cxi < W:
            depth_m = float(depth_arr[cyi, cxi]) / 1000.0
            if depth_m > 0:
                p_cam_graph = intr_inv @ np.array([cx, cy, 1.0]) * depth_m
                p_world_graph = R.T @ (p_cam_graph - t)
                spatial_err = float(np.linalg.norm(p_world_graph - p_world_truth))

        print(f"GRAPH_VS_TRUTH cam={cam_name} block={name} id={iid} "
              f"truth_px=({px:.1f},{py:.1f}) bbox_center=({cx:.1f},{cy:.1f}) "
              f"pixel_err={pixel_err:.2f} spatial_err_m={spatial_err:.4f} "
              f"bbox_wh=({x2-x1},{y2-y1}) cam_z={p_cam[2]:.4f}", flush=True)


def _grab_graph_payload(TASK_ENV, id_to_name_cache: dict):
    """On-the-fly per-camera segmentation/depth grab, mirroring
    scripts/precompute_segdepth_rmbench.py's technique but eval-time/live. Only called when
    usr_args['use_graph'] is set in deploy_policy.yml (Tier 2, best-effort)."""
    cameras = _iter_named_cameras(TASK_ENV.cameras)
    graphs = {}
    log_truth = os.environ.get("RMBENCH_LOG_GRAPH_VS_TRUTH")
    for cam_name, camera in cameras.items():
        if cam_name not in RMBENCH_CAMERAS:
            continue
        seg = _raw_actor_segmentation(camera)
        bboxes = _compute_bboxes(seg)
        depth_mm = _raw_depth_mm(camera)
        graphs[cam_name] = {
            "bboxes_xyxy": bboxes.tolist(),
            "depth_mm": depth_mm.tolist(),
            "intrinsic": camera.get_intrinsic_matrix().tolist(),
            "extrinsic": camera.get_extrinsic_matrix().tolist(),
            "instance_id_to_name": id_to_name_cache,
        }
        # Only shipped when a checkpoint actually needs it (cropped_image_feature modality) --
        # gated by env var since `seg` (already computed above for bboxes, free to reuse) is a
        # full per-pixel (H,W) array and JSON-serializing/socket-sending it every step for every
        # eval run would add real payload size for the checkpoints that don't use it.
        if os.environ.get("RMBENCH_GRAPH_NEEDS_CROP") == "1":
            # NOT .tolist(): the transport (numpy_to_json in this file's server/client
            # counterparts) already base64-encodes raw np.ndarray values directly, which is both
            # faster to encode/decode and smaller on the wire than JSON-serializing 76,800
            # individual Python ints as a nested list (measured ~2.2ms vs ~0.8ms encode alone,
            # before even counting the decode side) -- bboxes_xyxy/depth_mm above still use
            # .tolist() for historical reasons but are two orders of magnitude smaller, so it
            # was never worth revisiting there.
            graphs[cam_name]["instance_id_map"] = seg
        if log_truth and cam_name == "head_camera":
            _log_graph_vs_truth(TASK_ENV, cam_name, camera, bboxes, depth_mm)
    return graphs


def _endpose_payload(TASK_ENV):
    """Both end-effector poses (world frame, [x, y, z, qw, qx, qy, qz]), recorded in the demos by the same
    get_arm_pose call. Needed by the point_geom modalities of the SIR adapter (gripper offsets), shipped only
    when RMBENCH_SHIP_ENDPOSE=1 so every other checkpoint's payload is unchanged."""
    if os.environ.get("RMBENCH_SHIP_ENDPOSE") != "1":
        return None
    return {"left_endpose": np.asarray(TASK_ENV.get_arm_pose("left"), dtype=np.float32),
            "right_endpose": np.asarray(TASK_ENV.get_arm_pose("right"), dtype=np.float32)}


def _target_instance_id_for(TASK_ENV):
    """observe_and_pickup only: the true target's graph node instance id, for the
    graph_ground_truth_target_filter debug flag (drops the other 4 shelf candidates from the
    graph -- see sir_baseline/dataset/datasets.py's _rmbench_drop_wrong_candidates docstring for
    why this is a no-op unless that flag is set). None for every other task or if
    target_object_idx isn't set (defensive; should always be set once observe_and_pickup's
    load_actors() has run).

    Fixed shelf-slot instance ids, in task_env.object order -- same constant
    scripts/replay_observe_pickup_object_assignment.py validates against real segdepth
    instance_metadata, and scripts/precompute_observe_pickup_target_instance_id.py uses for the
    training-side lookup.
    """
    target_idx = getattr(TASK_ENV, "target_object_idx", None)
    if target_idx is None:
        return None
    candidate_ids = (69, 70, 71, 72, 73)
    return candidate_ids[int(target_idx)]


def _as_bool(value, default=True):
    """CLI --overrides only eval()s numeric-looking strings (see
    RMBench/script/policy_model_server.py:parse_args_and_config), so 'true'/'false' arrive as
    plain strings, not bools -- bool('false') is True in Python, so this needs explicit parsing."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes")


def _log_swap_residual(TASK_ENV):
    """Debug-only, swap_T-specific: recompute swap_T.py's own success-check quantities (position
    and angle residual of each T-block to its target pose) directly from the live client-side
    TASK_ENV, on every real closed-loop eval() call.

    Unlike swap_T.py's own internal SWAP_RESIDUAL print (gated inside check_success(), which is
    ALSO invoked by the harness's expert_check play_once() validation step, contaminating that
    log with scripted-demo residuals -- see this session's earlier finding), this function is
    only ever reached from eval() below, which the harness never calls during expert_check (that
    calls TASK_ENV.play_once() directly, a disjoint code path). So this is contamination-free by
    construction -- no post-hoc filtering needed. Math mirrors swap_T.py:check_success() exactly.
    Gated by env var so it never runs in normal eval."""
    b1 = getattr(TASK_ENV, "T_block1", None)
    b2 = getattr(TASK_ENV, "T_block2", None)
    tp1 = getattr(TASK_ENV, "target_pose1", None)
    tp2 = getattr(TASK_ENV, "target_pose2", None)
    vq1 = getattr(TASK_ENV, "verify_T_block1_q", None)
    vq2 = getattr(TASK_ENV, "verify_T_block2_q", None)
    if b1 is None or b2 is None or tp1 is None or tp2 is None or vq1 is None or vq2 is None:
        return

    def quat_angle_diff_rad(q, q_ref):
        q = np.asarray(q, dtype=float)
        q_ref = np.asarray(q_ref, dtype=float)
        q = q / (np.linalg.norm(q) + 1e-12)
        q_ref = q_ref / (np.linalg.norm(q_ref) + 1e-12)
        dot = np.clip(abs(np.dot(q, q_ref)), -1.0, 1.0)
        return 2.0 * np.arccos(dot)

    p1 = b1.get_pose()
    p2 = b2.get_pose()
    pos1_diff = np.linalg.norm(p1.p[:2] - np.asarray(tp2)[:2])
    pos2_diff = np.linalg.norm(p2.p[:2] - np.asarray(tp1)[:2])
    angle1 = quat_angle_diff_rad(p1.q, vq1)
    angle2 = quat_angle_diff_rad(p2.q, vq2)
    print(f"TASK_RESIDUAL step={TASK_ENV.take_action_cnt} "
          f"pos1_diff={pos1_diff:.5f} pos2_diff={pos2_diff:.5f} "
          f"angle1_deg={np.degrees(angle1):.3f} angle2_deg={np.degrees(angle2):.3f}", flush=True)


def _log_action_trace(TASK_ENV, actions):
    """Debug-only: append the raw per-step qpos action vector(s) returned by get_action() to a
    JSONL file, one line per executed action. Built to test whether an episode that never
    completes a grasp is a POLICY-OUTPUT collapse (actions go flat/near-repeated after an initial
    attempt) or an EXECUTION-layer stall (the model keeps emitting real, changing commands that
    the sim/controller isn't turning into motion) -- video alone can't distinguish these, and
    RMBench's eval pipeline does not otherwise persist per-step actions anywhere (only summary
    diagnostics + video are saved). Gated by RMBENCH_LOG_ACTIONS so it never runs in normal eval;
    path from RMBENCH_LOG_ACTIONS_PATH."""
    path = os.environ.get("RMBENCH_LOG_ACTIONS_PATH")
    if not path:
        return
    ep = int(getattr(TASK_ENV, "test_num", -1))
    with open(path, "a") as f:
        for j, a in enumerate(actions):
            f.write(json.dumps({
                "episode": ep,
                "step": int(TASK_ENV.take_action_cnt) + j,
                "action": np.asarray(a, dtype=float).round(5).tolist(),
            }) + "\n")


def _log_reference_visibility(TASK_ENV, graphs, ref_id=None):
    """Debug-only: log whether the reference-object instance id is present in any camera's live
    bboxes this step, i.e. whether graph_memory_append_reference_node's server-side t0 injection
    is currently backfilling an occluded object or the object is still genuinely visible. Tests
    the hypothesis that eval scenes occlude the reference object much sooner after t=0 than
    training demos do, and that the resulting occlusion event itself (not the actual scene
    geometry) is what the policy has learned to treat as "time to grasp" -- if eval occludes
    faster than training, that would fire the learned trigger early, matching the observed ~65-77
    step eval grasp vs ~120 step demo grasp. Gated by RMBENCH_LOG_REF_VISIBILITY_PATH so it never
    runs in normal eval."""
    path = os.environ.get("RMBENCH_LOG_REF_VISIBILITY_PATH")
    if not path:
        return
    ref_id = int(os.environ.get("RMBENCH_LOG_REF_VISIBILITY_ID", "74")) if ref_id is None else ref_id
    visible_cams = []
    for cam_name, g in graphs.items():
        ids = [int(b[0]) for b in g.get("bboxes_xyxy", [])]
        if ref_id in ids:
            visible_cams.append(cam_name)
    with open(path, "a") as f:
        f.write(json.dumps({
            "episode": int(getattr(TASK_ENV, "test_num", -1)),
            "step": int(TASK_ENV.take_action_cnt),
            "ref_id": ref_id,
            "visible_cams": visible_cams,
        }) + "\n")


def get_model(usr_args):  # Only ever called server-side -- heavy imports live here.
    # usr_args['sir_repo_path'] points at the temporal_scene_graphs checkout, e.g.
    # /mnt/projects/Temporal_Scene_Graphs/sir_rmbench/temporal_scene_graphs
    sir_repo_path = usr_args["sir_repo_path"]
    if sir_repo_path not in sys.path:
        sys.path.insert(0, sir_repo_path)

    from sir_baseline.rmbench_adapter import RMBenchModelAdapter

    checkpoint_epoch = usr_args.get("checkpoint_epoch")
    checkpoint_tag = f"epoch_{int(checkpoint_epoch)}" if checkpoint_epoch else "final"

    return RMBenchModelAdapter(
        checkpoint=usr_args["checkpoint"],
        device=usr_args.get("device"),
        execute_horizon=int(usr_args.get("execute_horizon", 64)),
        config_overrides=usr_args.get("config_overrides", []),
        use_ema=_as_bool(usr_args.get("use_ema"), default=True),
        checkpoint_tag=checkpoint_tag,
    )


def eval(TASK_ENV, model, observation):
    """Runs client-side (RMBench conda env) every sim step -- see module docstring.

    use_graph is read from the SIR_USE_GRAPH env var (set by eval.sh from deploy_policy.yml's
    use_graph field) rather than usr_args, because eval() never receives usr_args directly here
    -- only get_model() does, and get_model() never runs client-side (see module docstring).
    This flag is a client-side compute optimization only: the server already no-ops the graph
    path when the checkpoint's manager.graph_modalities is empty, regardless of this flag.
    """
    use_graph = os.environ.get("SIR_USE_GRAPH", "") == "1"
    if os.environ.get("RMBENCH_LOG_TASK_RESIDUAL") == "1":
        _log_swap_residual(TASK_ENV)

    if TASK_ENV.take_action_cnt == 0:
        instruction = TASK_ENV.get_instruction()
        model.call(func_name="set_instruction", obs={"instruction": instruction})
        # Cache the live scene's actor id->name mapping once per episode (cheap, reused every
        # step) rather than every eval() call.
        TASK_ENV._sir_id_to_name = _build_instance_id_to_name(TASK_ENV) if use_graph else {}
        TASK_ENV._sir_target_instance_id = _target_instance_id_for(TASK_ENV) if use_graph else None

    images, vector = encode_obs(observation)
    payload = {"vector": vector, "images": images}
    if use_graph:
        payload["graphs"] = _grab_graph_payload(TASK_ENV, TASK_ENV._sir_id_to_name)
        payload["target_instance_id"] = TASK_ENV._sir_target_instance_id
        ep = _endpose_payload(TASK_ENV)
        if ep is not None:
            payload["endpose"] = ep
        if os.environ.get("RMBENCH_LOG_REF_VISIBILITY_PATH"):
            _log_reference_visibility(TASK_ENV, payload["graphs"])

    # get_action already caps its return to usr_args['execute_horizon'] actions (default 1) --
    # see RMBenchModelAdapter.get_action. We execute exactly that many steps here and then
    # return; the outer harness (script/eval_policy_client.py) calls eval() again next sim step
    # with a freshly-fetched observation, whose get_action() call is what pushes that frame into
    # the server's history and runs inference on it. For every action *before* the last one in
    # this chunk we push the intermediate frame via update_obs (history only, no inference) so a
    # multi-slot chunk (execute_horizon > 1) doesn't desync the obs-window from real elapsed sim
    # time -- but we must NOT push the post-chunk frame here too, or the next eval() call's
    # get_action would double-count it (see RMBenchModelAdapter.update_obs vs get_action).
    actions = model.call(func_name="get_action", obs=payload)
    if os.environ.get("RMBENCH_LOG_ACTIONS") == "1":
        _log_action_trace(TASK_ENV, actions)
    for i, action in enumerate(actions):
        # 14-D qpos targets, or 16-D end-effector poses when the checkpoint uses manager.action_space=ee
        TASK_ENV.take_action(action, action_type="ee" if len(action) == 16 else "qpos")
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        if i == len(actions) - 1:
            break  # last slot in the chunk -- let the next eval() call's get_action handle it
        observation = TASK_ENV.get_obs()
        images, vector = encode_obs(observation)
        update_payload = {"vector": vector, "images": images}
        if use_graph:
            update_payload["graphs"] = _grab_graph_payload(TASK_ENV, TASK_ENV._sir_id_to_name)
            update_payload["target_instance_id"] = TASK_ENV._sir_target_instance_id
            ep = _endpose_payload(TASK_ENV)
            if ep is not None:
                update_payload["endpose"] = ep
        model.call(func_name="update_obs", obs=update_payload)


def reset_model(model):
    """Dead on the client/server path -- RMBench/script/eval_policy_client.py calls
    model.call(func_name='reset_model') directly (dispatches to
    RMBenchModelAdapter.reset_model server-side), bypassing this function entirely. Kept only for
    interface completeness / Pattern-A compatibility."""
    pass
