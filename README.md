# video-2-floorplan

A Visual SLAM system that processes a video of a room, builds a live 3-D map using keypoint tracking and a particle filter, then automatically generates a 2-D floor plan when finished.

---

## How it works

```
Video
  └─ FeatureExtractor     ORB / SIFT / AKAZE keypoints + CLAHE contrast boost
       └─ FeatureMatcher  BFMatcher + Lowe ratio test
            └─ VisualOdometry   Essential Matrix (RANSAC) → relative Pose
                 ├─ ParticleFilter   propagate with VO delta, reweight by
                 │                   match quality, systematic resample
                 ├─ SLAMMap          accumulates 3-D points + trajectory
                 └─ LiveVisualizer   real-time OpenCV composited display
                      └─ FloorPlanGenerator  Matplotlib 2-panel floor plan
```

### Step-by-step

1. **Feature extraction** — each frame is contrast-enhanced with CLAHE then keypoints are detected using ORB (default), SIFT, or AKAZE.
2. **Feature matching** — descriptors are matched between consecutive frames with a brute-force matcher and Lowe's ratio test to discard ambiguous matches.
3. **Visual odometry** — the Essential Matrix is computed from matched point pairs via RANSAC and decomposed into a relative rotation + translation, giving the camera's incremental motion.
4. **Particle filter** — a set of particles tracks camera position (x, y, z) and heading. Each particle is propagated with the VO delta plus Gaussian noise, then re-weighted by match quality. Systematic resampling fires when the effective sample size drops below 50 %.
5. **3-D mapping** — matched 2-D points are triangulated into 3-D world coordinates and accumulated in a point cloud (capped at 80 k points with outlier rejection).
6. **Live display** — a composited OpenCV window shows:
   - Camera feed annotated with detected keypoints
   - Top-down map (point cloud + VO trajectory + particle swarm)
   - Stats bar (frame, FPS, map size, particle-filter position estimate)
7. **Floor plan** — after processing, the 3-D point cloud is projected onto the horizontal (XZ) plane, smoothed with a Gaussian kernel, and rendered as a two-panel Matplotlib figure:
   - Left: point-density heat map with camera path overlay
   - Right: cleaned-up 2-D floor plan with wall contours and trajectory

---

## Installation

```bash
pip install -r requirements.txt
```

Requirements: `opencv-python`, `numpy`, `matplotlib`, `scipy` (see [requirements.txt](requirements.txt)).

---

## Usage

```bash
python slam.py <video_file> [options]
```

### Examples

```bash
# Basic run with defaults
python slam.py room.mp4

# Higher accuracy: more features, SIFT, process every frame
python slam.py room.mp4 --method SIFT --features 2000 --skip 0

# Faster: fewer particles, skip more frames
python slam.py room.mp4 --particles 100 --skip 2

# Adjust translation scale (indoor rooms ≈ 0.3–2.0)
python slam.py room.mp4 --scale 0.5
```

### All options

| Flag | Default | Description |
|---|---|---|
| `video` | *(required)* | Path to input video file |
| `--method` | `ORB` | Feature method: `ORB`, `SIFT`, or `AKAZE` |
| `--features` | `1500` | Max keypoints extracted per frame |
| `--particles` | `200` | Number of particles in the particle filter |
| `--skip` | `1` | Process every `(skip+1)`th frame — `0` = every frame |
| `--scale` | `1.0` | Translation scale multiplier (monocular ambiguity) |

### Live keyboard controls

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `+` | Zoom map in |
| `-` | Zoom map out |
| `A` | Toggle auto-scale on the map |

### Output

`floor_plan.png` is saved to the working directory when processing finishes.

---

## Class reference

| Class | File | Description |
|---|---|---|
| `Frame` | slam.py | Video frame with extracted keypoints and descriptors |
| `Pose` | slam.py | Camera pose (3×3 rotation + 3×1 translation) with `compose`, `position`, `matrix` helpers |
| `CameraIntrinsics` | slam.py | Pinhole camera model; focal length auto-estimated from frame dimensions |
| `FeatureExtractor` | slam.py | CLAHE pre-processing + ORB / SIFT / AKAZE detection and description |
| `FeatureMatcher` | slam.py | BFMatcher (Hamming for binary descriptors, L2 for float) with Lowe ratio test |
| `VisualOdometry` | slam.py | Essential Matrix → relative pose; point triangulation |
| `Particle` | slam.py | Single particle: position (x, y, z), heading (yaw), weight |
| `ParticleFilter` | slam.py | Predict → update (match quality) → systematic resample; ESS-triggered resampling |
| `SLAMMap` | slam.py | Point cloud + trajectory accumulator with outlier rejection and size cap |
| `LiveVisualizer` | slam.py | OpenCV composited display: annotated feed, top-down map, stats bar |
| `FloorPlanGenerator` | slam.py | Matplotlib 2-panel floor plan: density heat map + cleaned wall contours |
| `VideoSLAM` | slam.py | Main pipeline orchestrator |

---

## Tips for best results

- **Film slowly and smoothly** — fast pans or motion blur break feature matching.
- **Good lighting** — more keypoints are detected in well-lit scenes.
- **Walk the perimeter** — covering the room boundary gives the best floor plan shape.
- **`--skip 0`** processes every frame for maximum accuracy at the cost of speed.
- **`--scale`** compensates for monocular scale ambiguity; try values between `0.2` and `3.0` if the map looks squashed or stretched.
- SIFT produces more accurate matches than ORB but is slower; use SIFT when accuracy matters more than real-time performance.
- If the map diverges early, try `--features 2000` or reducing `--skip`.

---

## Limitations

- **Monocular scale ambiguity** — absolute metric scale cannot be recovered from a single camera without external reference. The `--scale` flag is a manual workaround.
- **No loop closure** — accumulated drift is not corrected when the camera revisits a location.
- **Textureless surfaces** — plain walls and ceilings produce few keypoints; the system works best with furniture, posters, or other visual structure.
- **Fast motion / motion blur** — causes feature matching to fail, producing gaps in the trajectory.
