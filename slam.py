#!/usr/bin/env python3
"""
Visual SLAM with Particle Filter for Room Mapping and Floor Plan Generation.

Pipeline:
  Video -> FeatureExtractor -> FeatureMatcher -> VisualOdometry
       -> ParticleFilter (pose refinement) -> SLAMMap (3D points + trajectory)
       -> LiveVisualizer (real-time) -> FloorPlanGenerator (2D output)

Usage:
  python slam.py <video_file> [options]
  python slam.py room.mp4 --method ORB --features 1500 --particles 200
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend; floor plan saves to file
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import argparse
import time
import sys
import os


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Frame:
    """One video frame with extracted keypoints and descriptors."""
    id: int
    image: np.ndarray
    gray: np.ndarray
    keypoints: List
    descriptors: Optional[np.ndarray]
    timestamp: float = 0.0


@dataclass
class Pose:
    """
    Camera pose expressed as (R | t) where R is 3×3 rotation and t is 3×1
    translation in the *world* frame.  A pose maps world points to camera
    coords:  p_cam = R @ p_world + t
    """
    R: np.ndarray
    t: np.ndarray

    def __post_init__(self):
        if self.R is None:
            self.R = np.eye(3)
        if self.t is None:
            self.t = np.zeros((3, 1))

    @staticmethod
    def identity() -> "Pose":
        return Pose(R=np.eye(3, dtype=np.float64),
                    t=np.zeros((3, 1), dtype=np.float64))

    def compose(self, other: "Pose") -> "Pose":
        """Return self ∘ other  (apply other first, then self)."""
        R = self.R @ other.R
        t = self.R @ other.t + self.t
        return Pose(R=R, t=t)

    def position(self) -> np.ndarray:
        """Camera centre in world coordinates: C = -R^T t."""
        return (-self.R.T @ self.t).flatten()

    def matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t.flatten()
        return T


# ---------------------------------------------------------------------------
# Camera intrinsics
# ---------------------------------------------------------------------------

class CameraIntrinsics:
    """Pinhole camera model (no distortion assumed after optional undistort)."""

    def __init__(self, width: int = 640, height: int = 480,
                 fx: float = None, fy: float = None,
                 cx: float = None, cy: float = None):
        self._build(width, height, fx, fy, cx, cy)

    def _build(self, w, h, fx, fy, cx, cy):
        self.width  = w
        self.height = h
        self.fx = fx or float(max(w, h))
        self.fy = fy or float(max(w, h))
        self.cx = cx or w / 2.0
        self.cy = cy or h / 2.0
        self.K = np.array([[self.fx, 0,       self.cx],
                           [0,       self.fy, self.cy],
                           [0,       0,       1.      ]], dtype=np.float64)
        self.dist = np.zeros(4, dtype=np.float64)

    def update(self, width: int, height: int):
        self._build(width, height, None, None, None, None)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """Detect and describe keypoints using ORB, SIFT, or AKAZE."""

    def __init__(self, method: str = "ORB", max_features: int = 2000):
        self.method = method.upper()
        self.max_features = max_features

        if self.method == "ORB":
            self._det = cv2.ORB_create(
                nfeatures=max_features, scaleFactor=1.2, nlevels=8,
                edgeThreshold=15, patchSize=31, fastThreshold=10,
            )
        elif self.method == "SIFT":
            self._det = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=0.03)
        elif self.method == "AKAZE":
            self._det = cv2.AKAZE_create()
        else:
            raise ValueError(f"Unknown feature method '{method}'. Choose ORB/SIFT/AKAZE.")

    def extract(self, frame_id: int, image: np.ndarray,
                timestamp: float = 0.0) -> Frame:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) \
            if image.ndim == 3 else image.copy()
        # Boost local contrast → more stable features
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)
        kps, descs = self._det.detectAndCompute(gray_eq, None)
        return Frame(id=frame_id, image=image, gray=gray,
                     keypoints=list(kps), descriptors=descs,
                     timestamp=timestamp)


# ---------------------------------------------------------------------------
# Feature matching
# ---------------------------------------------------------------------------

class FeatureMatcher:
    """Match descriptors between frames using Lowe's ratio test."""

    def __init__(self, method: str = "ORB", ratio: float = 0.75):
        self.ratio = ratio
        norm = cv2.NORM_HAMMING if method.upper() in ("ORB", "AKAZE") \
               else cv2.NORM_L2
        self._bf = cv2.BFMatcher(norm, crossCheck=False)

    def match(self, f1: Frame, f2: Frame
              ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (pts1, pts2) arrays of matched pixel coordinates."""
        if f1.descriptors is None or f2.descriptors is None:
            return np.empty((0, 2)), np.empty((0, 2))
        if len(f1.descriptors) < 4 or len(f2.descriptors) < 4:
            return np.empty((0, 2)), np.empty((0, 2))

        try:
            raw = self._bf.knnMatch(f1.descriptors, f2.descriptors, k=2)
        except cv2.error:
            return np.empty((0, 2)), np.empty((0, 2))

        good = [m for pair in raw
                if len(pair) == 2
                for m, n in [pair]
                if m.distance < self.ratio * n.distance]

        if len(good) < 8:
            return np.empty((0, 2)), np.empty((0, 2))

        pts1 = np.float32([f1.keypoints[m.queryIdx].pt for m in good])
        pts2 = np.float32([f2.keypoints[m.trainIdx].pt for m in good])
        return pts1, pts2


# ---------------------------------------------------------------------------
# Visual odometry
# ---------------------------------------------------------------------------

class VisualOdometry:
    """
    Estimate relative camera pose between two frames from matched 2-D points
    using the Essential Matrix + chirality check.
    """

    def __init__(self, camera: CameraIntrinsics):
        self.camera = camera

    def estimate_pose(self, pts1: np.ndarray,
                      pts2: np.ndarray) -> Optional[Pose]:
        """Return relative pose (prev → curr) or None on failure."""
        if len(pts1) < 8:
            return None
        try:
            E, mask = cv2.findEssentialMat(
                pts1, pts2, self.camera.K,
                method=cv2.RANSAC, prob=0.999, threshold=1.0)
            if E is None or mask is None:
                return None
            inliers = mask.ravel().astype(bool)
            if inliers.sum() < 6:
                return None
            _, R, t, _ = cv2.recoverPose(
                E, pts1[inliers], pts2[inliers], self.camera.K)
            return Pose(R=R, t=t)
        except cv2.error:
            return None

    def triangulate(self, pose1: Pose, pose2: Pose,
                    pts1: np.ndarray, pts2: np.ndarray
                    ) -> Optional[np.ndarray]:
        """Triangulate 3-D points (world frame) from two camera poses."""
        if len(pts1) < 4:
            return None
        P1 = self.camera.K @ np.hstack([pose1.R, pose1.t])
        P2 = self.camera.K @ np.hstack([pose2.R, pose2.t])
        try:
            pts4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
            w = pts4d[3]
            valid = np.abs(w) > 1e-6
            pts3d = (pts4d[:3, valid] / w[valid]).T
            # Keep only finite, reasonably close points
            finite = np.all(np.isfinite(pts3d), axis=1)
            pts3d = pts3d[finite]
            if len(pts3d) == 0:
                return None
            dists = np.linalg.norm(pts3d, axis=1)
            keep = dists < np.percentile(dists, 95)
            return pts3d[keep] if keep.sum() > 0 else None
        except cv2.error:
            return None


# ---------------------------------------------------------------------------
# Particle filter
# ---------------------------------------------------------------------------

class Particle:
    __slots__ = ("x", "y", "z", "yaw", "weight")

    def __init__(self, x=0., y=0., z=0., yaw=0., weight=1.):
        self.x = x; self.y = y; self.z = z
        self.yaw = yaw; self.weight = weight

    def copy(self) -> "Particle":
        return Particle(self.x, self.y, self.z, self.yaw, self.weight)


class ParticleFilter:
    """
    A simple particle filter that tracks camera position (x, y, z) and
    heading (yaw).  The motion model uses visual-odometry deltas; the
    observation model up-weights particles near the VO estimate based on
    feature-match quality.
    """

    def __init__(self, n: int = 200):
        self.n = n
        # Process noise (std)
        self._σ_xy  = 0.03
        self._σ_z   = 0.01
        self._σ_yaw = 0.03
        self.particles: List[Particle] = self._init()

    def _init(self) -> List[Particle]:
        return [Particle(
                    x=np.random.normal(0, 0.05),
                    y=np.random.normal(0, 0.05),
                    z=np.random.normal(0, 0.05),
                    yaw=np.random.normal(0, 0.05),
                    weight=1.0 / self.n)
                for _ in range(self.n)]

    # -- motion ---------------------------------------------------------------
    def predict(self, dx: float, dy: float, dz: float, dyaw: float = 0.):
        rng = np.random
        for p in self.particles:
            p.x   += dx   + rng.normal(0, self._σ_xy)
            p.y   += dy   + rng.normal(0, self._σ_xy)
            p.z   += dz   + rng.normal(0, self._σ_z)
            p.yaw += dyaw + rng.normal(0, self._σ_yaw)

    # -- update ---------------------------------------------------------------
    def update(self, match_quality: float):
        """
        Up-weight particles using a Gaussian centred on the origin (relative
        to the predicted position).  Better matches → tighter Gaussian.
        """
        sigma = max(0.05, 1.0 - match_quality) * 0.5
        xs = np.array([p.x for p in self.particles])
        ys = np.array([p.y for p in self.particles])
        mu_x, mu_y = xs.mean(), ys.mean()
        for p in self.particles:
            dx = p.x - mu_x; dy = p.y - mu_y
            p.weight *= np.exp(-0.5 * (dx**2 + dy**2) / sigma**2) + 1e-300
        self._normalise()

    def _normalise(self):
        total = sum(p.weight for p in self.particles)
        if total > 0:
            for p in self.particles:
                p.weight /= total

    # -- resampling -----------------------------------------------------------
    def resample(self):
        """Systematic resampling."""
        W = np.array([p.weight for p in self.particles])
        cum = np.cumsum(W)
        positions = (np.arange(self.n) + np.random.uniform()) / self.n
        new, j = [], 0
        for pos in positions:
            while j < len(cum) - 1 and cum[j] < pos:
                j += 1
            np = self.particles[j].copy()
            np.weight = 1.0 / self.n
            new.append(np)
        self.particles = new

    @property
    def ess(self) -> float:
        """Effective sample size.  Low ESS → resample."""
        W = np.array([p.weight for p in self.particles])
        return 1.0 / (W**2).sum()

    def estimate(self) -> Tuple[float, float, float, float]:
        """Weighted-mean estimate (x, y, z, yaw)."""
        W = np.array([p.weight for p in self.particles])
        xs   = np.array([p.x   for p in self.particles])
        ys   = np.array([p.y   for p in self.particles])
        zs   = np.array([p.z   for p in self.particles])
        yaws = np.array([p.yaw for p in self.particles])
        return float(W@xs), float(W@ys), float(W@zs), float(W@yaws)


# ---------------------------------------------------------------------------
# SLAM map
# ---------------------------------------------------------------------------

class SLAMMap:
    """Accumulates the 3-D point cloud and camera trajectory."""

    def __init__(self, max_points: int = 80_000):
        self._max = max_points
        self.points: List[List[float]] = []
        self.trajectory: List[np.ndarray] = []   # world positions
        self.pf_trajectory: List[Tuple]   = []   # PF estimates

    # ------------------------------------------------------------------
    def add_points(self, pts: np.ndarray):
        if pts is None or len(pts) == 0:
            return
        # Outlier rejection: keep within 2.5 std from median per axis
        med = np.median(pts, axis=0)
        std = pts.std(axis=0) + 1e-6
        keep = np.all(np.abs(pts - med) < 2.5 * std, axis=1)
        pts = pts[keep]
        if len(pts) == 0:
            return
        self.points.extend(pts.tolist())
        if len(self.points) > self._max:
            # Uniform thin-keep to stay under limit
            keep_idx = np.linspace(0, len(self.points) - 1,
                                   self._max, dtype=int)
            self.points = [self.points[i] for i in keep_idx]

    def add_pose(self, pose: Pose):
        self.trajectory.append(pose.position())

    def add_pf(self, est: Tuple):
        self.pf_trajectory.append(est)

    # ------------------------------------------------------------------
    @property
    def pts_array(self) -> np.ndarray:
        return np.array(self.points, dtype=np.float64) \
            if self.points else np.empty((0, 3))

    @property
    def traj_array(self) -> np.ndarray:
        return np.array(self.trajectory, dtype=np.float64) \
            if self.trajectory else np.empty((0, 3))


# ---------------------------------------------------------------------------
# Live visualizer (OpenCV)
# ---------------------------------------------------------------------------

class LiveVisualizer:
    """
    Composes the live display:
      [annotated camera frame] | [top-down map]
      [stats info bar]
    """

    MAP  = 420   # map canvas side length (px)
    INFO = 70    # info bar height (px)

    _COL = dict(
        bg         = (25,  25,  25 ),
        grid       = (55,  55,  55 ),
        axis       = (80,  80,  80 ),
        pts        = (80,  180, 255),
        traj_vo    = (0,   230, 100),
        traj_pf    = (255, 210, 0  ),
        particle   = (255, 160, 30 ),
        start      = (0,   255, 50 ),
        end        = (0,   80,  255),
        text       = (230, 230, 230),
        kp         = (0,   255, 0  ),
    )

    def __init__(self):
        self._scale  = 60.0     # pixels per metre
        self._centre = np.zeros(2)
        self.auto_scale = True

    # ------------------------------------------------------------------
    def make_map(self, slam: SLAMMap,
                 particles: Optional[List[Particle]] = None) -> np.ndarray:
        S = self.MAP
        canvas = np.full((S, S, 3), self._COL["bg"], dtype=np.uint8)
        self._grid(canvas)

        pts  = slam.pts_array
        traj = slam.traj_array

        if self.auto_scale and (len(pts) + len(traj)) > 0:
            self._fit(pts, traj)

        if len(pts)  > 0: self._draw_pts(canvas,  pts[:, [0, 2]])
        if len(traj) > 1: self._draw_traj(canvas, traj[:, [0, 2]])
        if particles:      self._draw_particles(canvas, particles)
        self._legend(canvas)
        return canvas

    def make_info(self, fid: int, total: int, fps: float,
                  n_pts: int, pf: Optional[Tuple] = None) -> np.ndarray:
        panel = np.full((self.INFO, 800, 3), (18, 18, 18), dtype=np.uint8)
        lines = [
            f"Frame {fid}/{total}   FPS {fps:.1f}   Map pts {n_pts}",
        ]
        if pf:
            lines.append(f"PF pos  x={pf[0]:.2f}  y={pf[1]:.2f}  z={pf[2]:.2f} m")
        for i, ln in enumerate(lines):
            cv2.putText(panel, ln, (10, 22 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        self._COL["text"], 1, cv2.LINE_AA)
        return panel

    def compose(self, frame: np.ndarray, map_view: np.ndarray,
                info: np.ndarray, kps: Optional[list] = None) -> np.ndarray:
        # Draw keypoints
        if kps:
            vis = cv2.drawKeypoints(frame, kps[:300], None,
                                    color=self._COL["kp"],
                                    flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)
        else:
            vis = frame.copy()

        target_h = 480
        fw = int(vis.shape[1] * target_h / vis.shape[0])
        vis = cv2.resize(vis, (fw, target_h))
        map_r = cv2.resize(map_view, (target_h, target_h))

        top = np.hstack([vis, map_r])
        total_w = top.shape[1]
        info_r = cv2.resize(info, (total_w, self.INFO))
        return np.vstack([top, info_r])

    # ------------------------------------------------------------------  internal helpers
    def _grid(self, c):
        S, sc = self.MAP, int(self._scale)
        cx = cy = S // 2
        for off in range(-(S // sc + 1) * sc, (S // sc + 2) * sc, sc):
            cv2.line(c, (cx + off, 0), (cx + off, S), self._COL["grid"], 1)
            cv2.line(c, (0, cy + off), (S, cy + off), self._COL["grid"], 1)
        cv2.line(c, (cx, 0), (cx, S), self._COL["axis"], 2)
        cv2.line(c, (0, cy), (S, cy), self._COL["axis"], 2)

    def _w2c(self, world2d: np.ndarray) -> np.ndarray:
        """World (x,z) → canvas (col,row) int array."""
        half = self.MAP // 2
        c = (world2d - self._centre) * self._scale
        return np.stack([half + c[..., 0],
                         half - c[..., 1]], axis=-1).astype(int)

    def _fit(self, pts: np.ndarray, traj: np.ndarray):
        parts = []
        if len(pts)  > 0: parts.append(pts[:, [0, 2]])
        if len(traj) > 0: parts.append(traj[:, [0, 2]])
        all2d = np.vstack(parts)
        med = np.median(all2d, axis=0)
        self._centre = med
        span = np.max(np.abs(all2d - med)) + 0.1
        self._scale = np.clip((self.MAP * 0.42) / span, 4, 600)

    def _draw_pts(self, canvas, pts2d: np.ndarray):
        idx = np.random.choice(len(pts2d),
                               min(4000, len(pts2d)), replace=False)
        for col, row in self._w2c(pts2d[idx]):
            if 0 <= col < self.MAP and 0 <= row < self.MAP:
                canvas[row, col] = self._COL["pts"]

    def _draw_traj(self, canvas, traj2d: np.ndarray):
        pts = self._w2c(traj2d)
        S = self.MAP
        for i in range(1, len(pts)):
            p1 = tuple(np.clip(pts[i-1], 0, S-1))
            p2 = tuple(np.clip(pts[i],   0, S-1))
            cv2.line(canvas, p1, p2, self._COL["traj_vo"], 2)
        cv2.circle(canvas,
                   tuple(np.clip(pts[0],  0, S-1)), 6, self._COL["start"], -1)
        cv2.circle(canvas,
                   tuple(np.clip(pts[-1], 0, S-1)), 6, self._COL["end"],   -1)

    def _draw_particles(self, canvas, particles: List[Particle]):
        W = np.array([p.weight for p in particles])
        mx = W.max() or 1.0
        S  = self.MAP
        for p, w in zip(particles, W):
            pos = self._w2c(np.array([[p.x, p.z]]))[0]
            col, row = pos
            if 0 <= col < S and 0 <= row < S:
                alpha = w / mx
                c = tuple(int(v * alpha) for v in self._COL["particle"])
                cv2.circle(canvas, (col, row), 2, c, -1)

    def _legend(self, canvas):
        items = [("Pts",      self._COL["pts"]),
                 ("Path",     self._COL["traj_vo"]),
                 ("Particle", self._COL["particle"])]
        y = 14
        for lbl, col in items:
            cv2.rectangle(canvas, (6, y-7), (14, y+3), col, -1)
            cv2.putText(canvas, lbl, (18, y+2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                        self._COL["text"], 1, cv2.LINE_AA)
            y += 17


# ---------------------------------------------------------------------------
# Floor plan generator (Matplotlib)
# ---------------------------------------------------------------------------

class FloorPlanGenerator:
    """
    Projects the accumulated 3-D map onto the horizontal (XZ) plane and
    produces a publication-quality 2-D floor plan.
    """

    def generate(self, slam: SLAMMap, save_path: str = "floor_plan.png"):
        pts  = slam.pts_array
        traj = slam.traj_array

        if len(pts) < 20:
            print("[FloorPlan] Not enough map points – skipping.")
            return

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        fig.patch.set_facecolor("#1e1e2e")
        fig.suptitle("Visual SLAM — 2D Floor Plan",
                     color="white", fontsize=18, fontweight="bold", y=1.01)

        self._density_view(axes[0], pts, traj)
        self._floor_plan_view(axes[1], pts, traj)

        plt.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"[FloorPlan] Saved → {save_path}")

    # ------------------------------------------------------------------
    @staticmethod
    def _clean(arr: np.ndarray, k: float = 2.5) -> np.ndarray:
        q1, q3 = np.percentile(arr, [25, 75], axis=0)
        iqr = q3 - q1
        ok = np.all((arr >= q1 - k*iqr) & (arr <= q3 + k*iqr), axis=1)
        return arr[ok]

    def _density_view(self, ax, pts: np.ndarray, traj: np.ndarray):
        p = self._clean(pts[:, [0, 2]])
        x, z = p[:, 0], p[:, 1]
        h, xe, ze = np.histogram2d(x, z, bins=120)
        h_s = gaussian_filter(h, sigma=2.0)

        cmap = LinearSegmentedColormap.from_list(
            "slam", ["#1e1e2e", "#e74c3c", "#f39c12", "#f1c40f"])
        ax.contourf(xe[:-1], ze[:-1], h_s.T, levels=30, cmap=cmap)
        ax.contour(xe[:-1],  ze[:-1], h_s.T, levels=6,
                   colors="white", linewidths=0.4, alpha=0.4)

        if len(traj) > 1:
            ax.plot(traj[:, 0], traj[:, 2], "#00e5ff",
                    lw=2, label="Camera path", zorder=5)
            ax.plot(traj[0,  0], traj[0,  2], "o", color="#00ff88",
                    ms=9, label="Start", zorder=6, markeredgecolor="white")
            ax.plot(traj[-1, 0], traj[-1, 2], "^", color="#ff4444",
                    ms=9, label="End",   zorder=6, markeredgecolor="white")
            ax.legend(facecolor="#2a2a3e", labelcolor="white", fontsize=9)

        ax.set_facecolor("#1e1e2e")
        ax.set_title("Point Density Map", color="white")
        ax.set_xlabel("X (m)", color="#aaaacc")
        ax.set_ylabel("Z (m)", color="#aaaacc")
        ax.tick_params(colors="#aaaacc")
        for sp in ax.spines.values(): sp.set_edgecolor("#444466")
        ax.set_aspect("equal")
        ax.grid(True, color="#333355", linewidth=0.4)

    def _floor_plan_view(self, ax, pts: np.ndarray, traj: np.ndarray):
        p = self._clean(pts[:, [0, 2]])
        if len(p) < 10:
            ax.text(0.5, 0.5, "Insufficient data",
                    transform=ax.transAxes, ha="center", color="white")
            return

        x, z = p[:, 0], p[:, 1]
        h, xe, ze = np.histogram2d(x, z, bins=100)
        h_s = gaussian_filter(h, sigma=1.5)

        # Floor fill
        ax.set_facecolor("#2d2d44")

        # Wall contours: above 65th-percentile density
        pos_vals = h_s[h_s > 0]
        thr = np.percentile(pos_vals, 65) if len(pos_vals) else 1
        ax.contourf(xe[:-1], ze[:-1], h_s.T,
                    levels=[thr, h_s.max()],
                    colors=["#4a4a6a"], alpha=0.7)
        ax.contour(xe[:-1], ze[:-1], h_s.T,
                   levels=[thr], colors=["#c0c0e0"], linewidths=1.8)

        # Point scatter (subsampled)
        n = min(8000, len(x))
        idx = np.random.choice(len(x), n, replace=False)
        ax.scatter(x[idx], z[idx], c="#8888cc", s=0.8, alpha=0.25, zorder=2)

        # Trajectory
        if len(traj) > 1:
            ax.plot(traj[:, 0], traj[:, 2], "#00e5ff",
                    lw=2.5, label="Camera path", zorder=5, alpha=0.9)
            ax.plot(traj[0,  0], traj[0,  2], "o", color="#00ff88",
                    ms=11, label="Start", zorder=6,
                    markeredgecolor="white", markeredgewidth=1)
            ax.plot(traj[-1, 0], traj[-1, 2], "^", color="#ff4444",
                    ms=11, label="End",   zorder=6,
                    markeredgecolor="white", markeredgewidth=1)
            ax.legend(facecolor="#2a2a3e", labelcolor="white", fontsize=9)

        # North arrow
        ax.annotate("N", xy=(0.95, 0.92), xycoords="axes fraction",
                    fontsize=12, color="white", ha="center",
                    fontweight="bold")
        ax.annotate("", xy=(0.95, 0.97), xycoords="axes fraction",
                    xytext=(0.95, 0.93), xycoords2="axes fraction",
                    arrowprops=dict(arrowstyle="->", color="white", lw=1.5))

        ax.set_title("2D Floor Plan", color="white")
        ax.set_xlabel("X (m)", color="#aaaacc")
        ax.set_ylabel("Z (m)", color="#aaaacc")
        ax.tick_params(colors="#aaaacc")
        for sp in ax.spines.values(): sp.set_edgecolor("#444466")
        ax.set_aspect("equal")
        ax.grid(True, color="#333355", linewidth=0.3, alpha=0.5)


# ---------------------------------------------------------------------------
# Main SLAM pipeline
# ---------------------------------------------------------------------------

class VideoSLAM:
    """
    Ties together all components:
      1. Read video frames
      2. Extract + match features
      3. Estimate relative pose (Visual Odometry)
      4. Propagate + update Particle Filter
      5. Triangulate 3-D map points
      6. Show live OpenCV display
      7. Generate floor plan when done
    """

    def __init__(self,
                 video_path: str,
                 method:      str = "ORB",
                 max_feats:   int = 1500,
                 n_particles: int = 200,
                 skip:        int = 1,
                 scale_hint:  float = 1.0):

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        self.video_path  = video_path
        self.skip        = max(0, skip)
        self.scale_hint  = scale_hint   # monocular scale multiplier

        # Components (camera updated once we know frame size)
        self.camera   = CameraIntrinsics()
        self.extractor = FeatureExtractor(method, max_feats)
        self.matcher   = FeatureMatcher(method)
        self.odometry  = VisualOdometry(self.camera)
        self.pf        = ParticleFilter(n_particles)
        self.map       = SLAMMap()
        self.viz       = LiveVisualizer()

        # State
        self.pose      = Pose.identity()
        self.prev_frame: Optional[Frame] = None
        self._fps_buf  = deque(maxlen=30)
        self._t_last   = 0.0

    # ------------------------------------------------------------------
    def _init_camera(self, w: int, h: int):
        self.camera.update(w, h)
        self.odometry = VisualOdometry(self.camera)

    # ------------------------------------------------------------------
    def _process(self, img: np.ndarray, fid: int) -> Frame:
        curr = self.extractor.extract(fid, img, time.time())

        if self.prev_frame is not None and curr.descriptors is not None:
            pts1, pts2 = self.matcher.match(self.prev_frame, curr)
            n_match = len(pts1)

            if n_match >= 8:
                rel = self.odometry.estimate_pose(pts1, pts2)
                quality = n_match / max(1, self.extractor.max_features)

                if rel is not None:
                    # Scale translation (monocular scale ambiguity)
                    rel.t *= self.scale_hint

                    # Compose global pose
                    self.pose = self.pose.compose(rel)
                    self.map.add_pose(self.pose)

                    # Particle filter
                    motion = self.pose.R.T @ rel.t.flatten()
                    self.pf.predict(float(motion[0]),
                                    float(motion[1]),
                                    float(motion[2]))
                    self.pf.update(quality)
                    if self.pf.ess < self.pf.n * 0.5:
                        self.pf.resample()
                    self.map.add_pf(self.pf.estimate())

                    # Triangulate relative to one frame back
                    if len(self.map.trajectory) >= 2:
                        p_prev = self.map.trajectory[-2]
                        prev_pose = Pose(
                            R=np.eye(3),
                            t=-p_prev.reshape(3, 1))
                        pts3d = self.odometry.triangulate(
                            prev_pose, self.pose, pts1, pts2)
                        if pts3d is not None:
                            # Express in world frame
                            world = (self.pose.R.T
                                     @ (pts3d.T - self.pose.t)).T
                            self.map.add_points(world)

        self.prev_frame = curr
        return curr

    # ------------------------------------------------------------------
    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            sys.exit(f"[ERROR] Cannot open video: {self.video_path}")

        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_v  = cap.get(cv2.CAP_PROP_FPS) or 30
        w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"[SLAM] {w}×{h} @ {fps_v:.1f} fps  |  {total} frames  |  "
              f"skip={self.skip}")
        self._init_camera(w, h)

        cv2.namedWindow("Video SLAM", cv2.WINDOW_NORMAL)
        print("[SLAM] Press  Q / ESC=quit   +/-=zoom   A=auto-scale")

        fid = 0
        self._t_last = time.time()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                fid += 1
                if self.skip > 0 and fid % (self.skip + 1) != 0:
                    continue

                # FPS
                now = time.time()
                self._fps_buf.append(1.0 / max(now - self._t_last, 1e-9))
                self._t_last = now
                fps = float(np.mean(self._fps_buf))

                # Core processing
                curr = self._process(frame, fid)

                # Visualise
                map_view = self.viz.make_map(self.map, self.pf.particles)
                pf_est   = self.pf.estimate()
                info     = self.viz.make_info(fid, total, fps,
                                              len(self.map.points), pf_est)
                display  = self.viz.compose(frame, map_view, info,
                                            curr.keypoints)
                cv2.imshow("Video SLAM", display)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("[SLAM] Stopped by user.")
                    break
                elif key == ord("+"):
                    self.viz._scale *= 1.25
                    self.viz.auto_scale = False
                elif key == ord("-"):
                    self.viz._scale /= 1.25
                    self.viz.auto_scale = False
                elif key == ord("a"):
                    self.viz.auto_scale = not self.viz.auto_scale
                    status = "ON" if self.viz.auto_scale else "OFF"
                    print(f"[SLAM] Auto-scale {status}")

        finally:
            cap.release()
            cv2.destroyAllWindows()

        print(f"\n[SLAM] Done.  Frames={fid}  "
              f"MapPts={len(self.map.points)}  "
              f"Traj={len(self.map.trajectory)}")

        if len(self.map.trajectory) >= 5:
            print("[SLAM] Generating floor plan …")
            FloorPlanGenerator().generate(
                self.map, save_path="floor_plan.png")
        else:
            print("[SLAM] Too few keyframes — no floor plan generated.")
            print("       Try reducing --skip or using a longer/slower video.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Visual SLAM · Particle Filter · Room Mapping → Floor Plan",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("video",
                    help="Input video file (e.g. room.mp4)")
    ap.add_argument("--method",    choices=["ORB", "SIFT", "AKAZE"],
                    default="ORB",
                    help="Feature extraction method")
    ap.add_argument("--features",  type=int, default=1500,
                    help="Max keypoints per frame")
    ap.add_argument("--particles", type=int, default=200,
                    help="Particle filter size")
    ap.add_argument("--skip",      type=int, default=1,
                    help="Process every (skip+1)th frame "
                         "(0=all, 1=every-other, …)")
    ap.add_argument("--scale",     type=float, default=1.0,
                    help="Translation scale hint (monocular ambiguity)")
    args = ap.parse_args()

    header = "=" * 58
    print(header)
    print("  Visual SLAM  —  Room Mapping & Floor Plan Generator")
    print(header)
    print(f"  video    : {args.video}")
    print(f"  method   : {args.method}")
    print(f"  features : {args.features}")
    print(f"  particles: {args.particles}")
    print(f"  skip     : {args.skip}")
    print(f"  scale    : {args.scale}")
    print(header)
    print()

    VideoSLAM(
        video_path  = args.video,
        method      = args.method,
        max_feats   = args.features,
        n_particles = args.particles,
        skip        = args.skip,
        scale_hint  = args.scale,
    ).run()


if __name__ == "__main__":
    main()
