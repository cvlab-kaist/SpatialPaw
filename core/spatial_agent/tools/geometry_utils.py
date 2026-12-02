# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""Geometry utility module.  All operations on numpy arrays."""

from typing import Optional, Tuple

import numpy as np

from spatial_agent.tools.base import CPUTool


class GeometryUtils(CPUTool):
    """Common geometric computation utilities.

    All methods operate on ``np.ndarray`` and return numpy types.
    """

    @staticmethod
    def rotation_matrix_from_vectors(v_from, v_to) -> np.ndarray:
        """Compute rotation matrix that rotates ``v_from`` to ``v_to``.

        Both inputs are ``(3,)`` vectors (need not be unit).
        Returns ``(3, 3)`` rotation matrix.
        """
        v_from = np.asarray(v_from, dtype=np.float64)
        v_to = np.asarray(v_to, dtype=np.float64)
        a = v_from / (np.linalg.norm(v_from) + 1e-12)
        b = v_to / (np.linalg.norm(v_to) + 1e-12)
        v = np.cross(a, b)
        c = np.dot(a, b)
        if np.linalg.norm(v) < 1e-8:
            # Vectors are (anti)parallel
            if c > 0:
                return np.eye(3)
            # 180-degree rotation about any perpendicular axis
            perp = np.array([1, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1, 0])
            perp = perp - np.dot(perp, a) * a
            perp = perp / np.linalg.norm(perp)
            return 2 * np.outer(perp, perp) - np.eye(3)

        vx = np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0],
        ])
        return np.eye(3) + vx + vx @ vx / (1.0 + c)

    @staticmethod
    def fit_ground_plane_ransac(
        points: np.ndarray,
        confidence: np.ndarray,
        conf_threshold: float = 0.3,
        n_iterations: int = 1000,
        inlier_threshold: float = 0.05,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """RANSAC ground plane fitting.

        Args:
            points: ``(H, W, 3)`` or ``(N, 3)`` point cloud.
            confidence: matching shape without last dim.
            conf_threshold: minimum confidence to include point.
            n_iterations: RANSAC iterations.
            inlier_threshold: distance to plane for inlier.

        Returns:
            ``(plane_normal, inlier_mask)`` or ``(None, None)`` if fitting fails.
        """
        pts = points.reshape(-1, 3)
        conf = confidence.reshape(-1)
        mask = conf > conf_threshold
        valid_pts = pts[mask]

        if len(valid_pts) < 100:
            return None, None

        best_normal = None
        best_inliers = 0
        best_mask = None
        rng = np.random.default_rng(42)

        for _ in range(n_iterations):
            idx = rng.choice(len(valid_pts), size=3, replace=False)
            p0, p1, p2 = valid_pts[idx]
            v1 = p1 - p0
            v2 = p2 - p0
            normal = np.cross(v1, v2)
            norm = np.linalg.norm(normal)
            if norm < 1e-8:
                continue
            normal = normal / norm

            # Distance from all points to the plane
            dists = np.abs(np.dot(valid_pts - p0, normal))
            inlier_mask = dists < inlier_threshold
            n_inliers = inlier_mask.sum()

            if n_inliers > best_inliers:
                best_inliers = n_inliers
                best_normal = normal
                best_mask = inlier_mask

        if best_normal is None or best_inliers < 50:
            return None, None

        # Refit plane from all inliers using SVD (least-squares)
        inlier_pts = valid_pts[best_mask]
        centroid = inlier_pts.mean(axis=0)
        _, _, vh = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
        best_normal = vh[-1]  # last right singular vector = plane normal

        # NOTE: The normal sign is ambiguous.  The caller is responsible
        # for disambiguating (e.g. using the camera's known "up" direction).
        return best_normal, best_mask

    def __repr__(self) -> str:
        return "GeometryUtils(static methods: rotation_matrix_from_vectors, fit_ground_plane_ransac)"
