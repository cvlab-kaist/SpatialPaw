# Copyright (c) 2026, the SpatialPaw authors. Written for the spatial_agent package, which is derived from SpatialClaw (NVIDIA).
# For non-commercial scientific research use only; license terms in LICENSE (the same terms as core/LICENSE).
"""Question-selected, fixed-reference text graphs; geometry stays on the CPU."""

# Texts of the TextGraph (header, notes, error messages), kept together.
T01 = """[Text graph] Positions are predicted meters by DepthAnythingV3 in the fixed reference frame below: +x = right, +y = up, -z = forward (the same forward sign as Reconstruct's world frame).
The reference origin and heading can differ from Reconstruct's world origin and axes. Do not compare a TG coordinate directly with recon.points world XYZ. Convert a world point with p_tg = axes_world @ (p_world - origin_world), using tg.data["reference"].
dist = straight-line distance from the reference origin. bearing = horizontal angle from -z (0° = straight ahead,
positive = to the right, negative = to the left). velocity = change in position per real second, in the same axes.
Camera heading is the horizontal facing direction relative to camera 0 (0° = same direction, positive = turned right), binned into eight directions; it does not depend on the chosen ref or describe camera travel. A near-vertical camera has no horizontal heading (—).
Camera "at" = where the camera is relative to the reference origin, as a bearing from -z with the same eight bins (e.g. back-right = behind and to the right of the reference)."""
T02 = "objects must be a dict {name: masks}, where masks is the (T, n, H, W) array returned by SAM3 for the same frames."
T03 = "Note: key_frames is ignored; all {n} reconstructed frames are included. Detailed output uses the first and last frames."
T04 = '"{name}" is not visible in frame {k}, so it cannot be the reference. Pick a frame where it is visible.'
T05 = 'Orient Anything could not estimate where "{name}" is facing in frame {k} ({reason}). Look at that frame (video frame_index {fi} = recon.frame_indices[{k}]) and pass your answer as the 4th item of ref, e.g. ref=("object", "{name}", {k}, "toward camera"). Allowed: toward camera, away from camera, left, right, toward camera left/right, away from camera left/right.'
T06 = "Note: used the Orient Anything facing (conf {c:.2f}); your facing answer was ignored."
T07 = "Shown: frame 0, the last frame, and one frame every {stride} frames in between (stride {stride}) to keep this output short (target {budget} characters). One frame in full: print(tg.frame(k))."
PRINT_BUDGET = 3500  # print(tg) must fit the agent feedback stdout cap (4000) with room for other prints

from itertools import combinations

import numpy as np
from PIL import Image

from spatial_agent.tools.base import CPUTool, GPUTool

MIN_VISIBLE_PIXELS = 16
MIN_OA_PIXELS = 400
MIN_PLANAR_NORM = float(np.sin(np.deg2rad(2.0)))


def _position(k, n):
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not -n <= k < n:
        raise ValueError(f"Frame position must be an integer in -{n}..{n - 1}; got {k!r}.")
    return int(k) % n


def _planar(direction, up):
    direction = np.asarray(direction, dtype=np.float64)
    projected = direction - up * np.dot(direction, up)
    norm = np.linalg.norm(projected)
    if not np.isfinite(norm) or norm < MIN_PLANAR_NORM:
        return None
    return projected / norm


def oa_forward_world(azimuth_deg, polar_deg, camera_to_world):
    """OA az=0 faces camera, az=90 image-left; camera axes are right/down/forward.

    OA positive polar points up, hence negative camera Y. This directly builds
    the OpenCV camera vector, then uses c2w R (never R.T or a renderer y-flip).
    """
    az, pol = np.deg2rad([azimuth_deg, polar_deg])
    camera_vector = np.array([-np.sin(az), -np.sin(pol) * np.cos(az), -np.cos(pol) * np.cos(az)])
    return np.asarray(camera_to_world, dtype=float)[:3, :3] @ camera_vector


def _agent_forward(answer, pose, up):
    if not isinstance(answer, str):
        raise ValueError("The fallback facing answer must be a direction string.")
    words = " ".join(answer.lower().replace(",", " ").split())
    directions = {
        "toward camera": (0, -1), "away from camera": (0, 1),
        "left": (-1, 0), "right": (1, 0),
        "toward camera left": (-1, -1), "toward camera right": (1, -1),
        "away from camera left": (-1, 1), "away from camera right": (1, 1),
    }
    if words not in directions:
        raise ValueError(f"Unsupported fallback facing {answer!r}; allowed: {', '.join(directions)}.")
    x, z = directions[words]
    return _planar(pose[:3, :3] @ np.array([x, 0.0, z]) / np.hypot(x, z), up)


_DIRECTION_WORDS = ("front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left")


def _direction_word(angle):
    return _DIRECTION_WORDS[int(np.floor((angle + 22.5) / 45.0)) % 8]


def _bearing(position):
    if np.hypot(position[0], position[2]) < 1e-9:
        return None, None
    angle = float(np.rad2deg(np.arctan2(position[0], -position[2])))
    return angle, _direction_word(angle)


def _camera_heading(pose, first_forward, first_right, up):
    """Signed horizontal yaw from camera 0, positive toward its image-right."""
    if first_forward is None:
        return None, None
    forward = _planar(pose[:3, 2], up)
    if forward is None:
        return None, None
    angle = float(np.rad2deg(np.arctan2(
        np.dot(forward, first_right), np.dot(forward, first_forward)
    )))
    return angle, _direction_word(angle)


def _velocity(positions, times, k):
    # Do not bridge invisible frames or invent stationary velocity for one image.
    n = len(times)
    if n < 2 or positions[k] is None:
        return None
    a, b = (0, 1) if k == 0 else ((n - 2, n - 1) if k == n - 1 else (k - 1, k + 1))
    if positions[a] is None or positions[b] is None or times[b] <= times[a]:
        return None
    return (positions[b] - positions[a]) / (times[b] - times[a])


def _xyz(values, decimals=2):
    return "(" + ", ".join(f"{0.0 if abs(v) < 0.5 * 10**-decimals else v:.{decimals}f}" for v in values) + ")"


def _bearing_text(angle, word, short=False):
    if angle is None:
        return "—"
    if short:
        return f"{abs(angle):.0f}°" + ("R" if angle > 0 else "L" if angle < 0 else "")
    side = "right" if angle > 0 else "left" if angle < 0 else "ahead"
    return f"{abs(angle):.0f}° {side} ({word})"


def _heading_text(angle, word):
    if angle is None:
        return "—"
    signed_angle = "0" if abs(angle) < 0.5 else f"{angle:+.0f}"
    return f"{signed_angle}° ({word}) vs camera 0"


class TextGraph:
    """Computed, JSON-compatible ``data`` and on-demand text views."""

    def __init__(self, data):
        self.data = data

    def _header(self):
        d, r = self.data, self.data["reference"]
        ref = f'{r["name"]} @ frame {r["frame"]} (t={r["time_s"]:.2f}s)'
        if r["kind"] == "object":
            if r["facing_source"] == "orient_anything":
                ref += f', facing: Orient Anything (conf {r["confidence"]:.2f})'
            else:
                ref += f', facing: agent answer "{r["agent_answer"]}" (Orient Anything failed: {r["oa_error"]})'
        keys = ", ".join(f'{k} (t={d["frames"][k]["time_s"]:.2f}s)' for k in d["key_frames"])
        lines = [T01, "[Reference] " + ref, "[Objects] " + ", ".join(d["objects"]), "[Detailed frames] " + keys]
        if r.get("ignored_agent_answer"):
            lines.append(T06.format(c=r["confidence"]))
        return "\n".join(lines)

    def _frame(self, k, key=False):
        f = self.data["frames"][k]
        lines = [f'[Frame {k} | t={f["time_s"]:.2f}s]' + (" ★detail" if key else "")]
        width = max([len("camera"), *(len(name) for name in self.data["objects"])])
        lines.append(f'  {"camera":<{width}} : pos {_xyz(f["camera_position"])}  at {_bearing_text(f["camera_bearing_deg"], f["camera_bearing_word"])}  heading {_heading_text(f["camera_heading_deg"], f["camera_heading_word"])}')
        for name, obj in f["objects"].items():
            prefix = f"  {name:<{width}} : "
            if not obj["visible"]:
                lines.append(prefix + "not visible")
                continue
            velocity = "—" if obj["velocity"] is None else _xyz(obj["velocity"])
            speed = "—" if obj["speed"] is None else f'{obj["speed"]:.2f}'
            lines.append(prefix + f'visible  pos {_xyz(obj["position"])}  dist {obj["distance"]:.2f}m  '
                         + f'bearing {_bearing_text(obj["bearing_deg"], obj["bearing_word"])}  '
                         + f'velocity {velocity} m/s, speed {speed}')
        if f["pairs"]:
            pairs = []
            for pair in f["pairs"]:
                value = "—" if pair["distance"] is None else f'{pair["distance"]:.2f}m'
                pairs.append(f'{pair["objects"][0]}–{pair["objects"][1]} {value}')
            lines.append("  pairs    : " + " | ".join(pairs))
        return "\n".join(lines)

    def _summary(self, k):
        f = self.data["frames"][k]
        parts = []
        for name, obj in f["objects"].items():
            if obj["visible"]:
                parts.append(f'{name} {_xyz(obj["position"], 1)} {obj["distance"]:.1f}m '
                             + _bearing_text(obj["bearing_deg"], obj["bearing_word"], short=True))
            else:
                parts.append(f"{name} —")
        return (f'[f{k} t={f["time_s"]:.2f}s] camera {_xyz(f["camera_position"], 1)} '
                f'at {_bearing_text(f["camera_bearing_deg"], f["camera_bearing_word"], short=True)} '
                f'heading {_heading_text(f["camera_heading_deg"], f["camera_heading_word"])} | '
                + " | ".join(parts))

    def _render(self, stride):
        n = len(self.data["frames"])
        keys = {0, n - 1}
        shown = sorted(set(range(0, n, stride)) | keys)
        return "\n".join([self._header(), *(self._frame(k, True) if k in keys else self._summary(k) for k in shown),
                          T07.format(stride=stride, budget=PRINT_BUDGET)])

    def __str__(self):
        # Smallest stride whose output fits PRINT_BUDGET; frame 0 and the last frame are always detailed.
        n = len(self.data["frames"])
        for stride in range(1, max(n, 1) + 1):
            text = self._render(stride)
            if len(text) <= PRINT_BUDGET:
                return text
        return text

    def frame(self, k):
        return self._frame(_position(k, len(self.data["frames"])))


class TextGraphTool(CPUTool):
    def __init__(self, metadata=None, gpu_tool_max_retries=3):
        self._metadata = metadata
        self._oa = GPUTool("spatial_OrientAnything", gpu_tool_max_retries)

    def _oa_facing(self, rgb_k, mask, pose_k, up):
        """Orient Anything facing for one object in one frame -> (planar world forward or None, OA result, reason)."""
        if mask.sum() < MIN_OA_PIXELS:
            return None, None, "mask too small"
        image = Image.fromarray(rgb_k, mode="RGB")
        # Infrastructure errors propagate; they are not a facing fallback.
        result = self._oa._call_remote("estimate_facing", image=image, mask=mask)
        if hasattr(result, "result"):
            if getattr(result, "err", None):
                raise RuntimeError(f"Orient Anything failed: {result.err}")
            result = result.result
        if result.get("error"):
            if result["error"] not in ("mask absent", "mask too small"):
                raise RuntimeError(f"Orient Anything failed: {result['error']}")
            return None, result, result["error"]
        values = [result[key] for key in ("azimuth_deg", "polar_deg", "confidence")]
        if not np.isfinite(values).all():
            raise RuntimeError("Orient Anything returned non-finite output.")
        forward = _planar(oa_forward_world(values[0], values[1], pose_k), up)
        return forward, result, None if forward is not None else "no horizontal facing component"

    def _times(self, indices):
        fps = getattr(self._metadata, "fps", None)
        if fps is None or not np.isfinite(fps) or fps <= 0:
            raise ValueError("TextGraph needs the video's real fps in metadata; frame positions are not timestamps.")
        return np.asarray(indices, dtype=float) / float(fps)

    def build(self, recon, objects, ref, key_frames=None):
        """Use every recon frame; legacy key_frames is accepted but ignored.

        Pass ref as the third positional argument or by name. The old
        key_frames keyword is still accepted but does not select frames.
        """
        indices = list(recon.frame_indices)
        n = len(indices)
        if not n or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i < 0 for i in indices):
            raise ValueError("TextGraph requires nonnegative integer recon.frame_indices.")
        if any(b <= a for a, b in zip(indices, indices[1:])):
            raise ValueError("TextGraph requires strictly increasing recon.frame_indices.")
        times = self._times(indices)
        points = np.asarray(recon.points.points)
        if points.ndim != 4 or points.shape[0] != n or points.shape[-1] != 3:
            raise ValueError("TextGraph requires a point map (T, H, W, 3) matching recon.frame_indices.")
        # Current Reconstruction stores RGB privately. Support its public spelling
        # when available without changing Reconstruct or using original input images.
        rgb = np.asarray(getattr(recon, "rgb", getattr(recon, "_rgb", None)))
        if rgb.shape != points.shape or rgb.dtype != np.uint8:
            raise ValueError("TextGraph requires recon RGB uint8 (T, H, W, 3) at the same resolution as its point map and masks.")
        keys = sorted({0, n - 1})
        if key_frames is not None:
            print(T03.format(n=n))
        poses = np.asarray(recon.extrinsics.camera_poses, dtype=float)
        if poses.shape != (n, 4, 4) or not np.isfinite(poses).all():
            raise ValueError("TextGraph requires finite camera-to-world poses for every frame.")
        up = np.asarray(recon.gravity_direction, dtype=float)
        # Reconstruction.gravity_direction stores UP, despite its legacy name.
        if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-9:
            raise ValueError("Reconstruction has no valid up direction.")
        up = up / np.linalg.norm(up)
        first_camera_forward = _planar(poses[0, :3, 2], up)
        first_camera_right = None if first_camera_forward is None else np.cross(first_camera_forward, up)
        if not isinstance(objects, dict):
            raise ValueError(T02)
        channels, aliases = {}, {}
        shape = tuple(recon.points.points.shape[1:3])
        for name, masks in objects.items():
            if not isinstance(name, str) or not name.strip() or name == "camera":
                raise ValueError(T02)
            m = np.asarray(masks)
            if m.ndim != 4 or m.shape[0] != n or m.shape[2:] != shape or m.dtype.kind not in "bifu":
                raise ValueError(T02)
            if m.dtype != bool and (not np.isfinite(m).all() or not np.isin(m, [0, 1]).all()):
                raise ValueError(T02)
            m = m.astype(bool, copy=False)
            for j in range(m.shape[1]):
                label = f"{name}#{j + 1}"
                if label in channels:
                    raise ValueError(T02)
                channels[label] = m[:, j]
            aliases[name] = [f"{name}#{j + 1}" for j in range(m.shape[1])]

        world = {}
        for name, masks in channels.items():
            track = []
            for k, mask in enumerate(masks):
                if np.count_nonzero(mask) < MIN_VISIBLE_PIXELS:
                    track.append(None)
                    continue
                # Drop non-finite DA3 points before using the standard centroid.
                valid_mask = mask & np.isfinite(recon.points[k]).all(axis=-1)
                if not valid_mask.any():
                    track.append(None)
                    continue
                point = np.asarray(recon.get_centroid_3d(valid_mask, k, 0), dtype=float)
                track.append(point if point.shape == (3,) and np.isfinite(point).all() else None)
            world[name] = track

        if not isinstance(ref, (tuple, list)) or not ref:
            raise ValueError('ref must be ("camera", k) or ("object", name, k[, facing]).')
        reference = {"kind": ref[0]}
        if ref[0] == "camera" and len(ref) == 2:
            k = _position(ref[1], n)
            origin = poses[k, :3, 3]
            forward = _planar(poses[k, :3, 2], up)
            if forward is None:
                raise ValueError("Reference camera has no horizontal forward component. Pick another reference frame.")
            reference["name"] = "camera"
        elif ref[0] == "object" and len(ref) in (3, 4):
            name, k = ref[1], _position(ref[2], n)
            if not isinstance(name, str):
                raise ValueError("Reference object name must be a string.")
            if name in aliases:
                choices = aliases[name]
                if len(choices) != 1:
                    raise ValueError(f'Reference "{name}" has {len(choices)} instances; choose an explicit instance: {choices}.')
                name = choices[0]
            if name not in world or world[name][k] is None:
                raise ValueError(T04.format(name=name, k=k))
            origin = world[name][k]
            answer = ref[3] if len(ref) == 4 else None
            mask = channels[name][k]
            forward, result, reason = self._oa_facing(rgb[k], mask, poses[k], up)
            if reason is not None:
                if answer is None:
                    raise ValueError(T05.format(name=name, k=k, fi=int(recon.frame_indices[k]), reason=reason))
                forward = _agent_forward(answer, poses[k], up)
                if forward is None:
                    raise ValueError(T05.format(name=name, k=k, fi=int(recon.frame_indices[k]), reason=reason + "; agent direction has no horizontal component"))
                reference.update(facing_source="agent", agent_answer=answer, oa_error=reason, confidence=None)
            else:
                reference.update(facing_source="orient_anything", confidence=float(result["confidence"]),
                                 azimuth_deg=float(result["azimuth_deg"]), polar_deg=float(result["polar_deg"]),
                                 ignored_agent_answer=answer is not None)
            reference["name"] = name
        else:
            raise ValueError('ref must be ("camera", k) or ("object", name, k[, facing]).')
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        # Match Reconstruct's right-handed convention: forward is local -Z.
        axes = np.stack([right, up, -forward])
        reference.update(frame=k, video_frame_index=int(indices[k]), time_s=float(times[k]),
                         origin_world=origin.tolist(), axes_world=axes.tolist())
        local = {name: [None if p is None else axes @ (p - origin) for p in track] for name, track in world.items()}
        rows = []
        for k in range(n):
            heading_deg, heading_word = _camera_heading(
                poses[k], first_camera_forward, first_camera_right, up
            )
            cam_bearing_deg, cam_bearing_word = _bearing(axes @ (poses[k, :3, 3] - origin))
            entries = {}
            for name, track in local.items():
                position = track[k]
                entry = {"visible": position is not None, "position": None, "distance": None,
                         "bearing_deg": None, "bearing_word": None, "velocity": None, "speed": None}
                if position is not None:
                    angle, word = _bearing(position)
                    velocity = _velocity(track, times, k)
                    entry.update(position=position.tolist(), distance=float(np.linalg.norm(position)),
                                 bearing_deg=angle, bearing_word=word,
                                 velocity=None if velocity is None else velocity.tolist(),
                                 speed=None if velocity is None else float(np.linalg.norm(velocity)))
                entries[name] = entry
            pairs = []
            for a, b in combinations(local, 2):
                pa, pb = local[a][k], local[b][k]
                pairs.append({"objects": [a, b], "distance": None if pa is None or pb is None else float(np.linalg.norm(pa - pb))})
            rows.append({"frame": k, "video_frame_index": int(indices[k]), "time_s": float(times[k]),
                         "camera_position": (axes @ (poses[k, :3, 3] - origin)).tolist(),
                         "camera_heading_deg": heading_deg, "camera_heading_word": heading_word,
                         "camera_bearing_deg": cam_bearing_deg, "camera_bearing_word": cam_bearing_word,
                         "objects": entries, "pairs": pairs})
        return TextGraph({"reference": reference, "objects": list(channels), "key_frames": keys, "frames": rows})
