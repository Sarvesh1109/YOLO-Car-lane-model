# Road Lane Line Detection

Detecting lane lines is a fundamental perception task for autonomous and driver-assist vehicles: knowing where the lane boundaries are, and their curvature, is what tells a car when and how much to steer. This repository documents **three progressively more sophisticated approaches** to the problem, built across three notebooks — starting from a classic, rule-based pipeline and ending with a deep learning segmentation model.

| Notebook | Approach | Handles curves? | Handles varying light/color? |
|---|---|---|---|
| `Base_lane_lines_detection-checkpoint.ipynb` | Canny edge detection + Hough transform | ❌ | ❌ |
| `Advanced_lane_lines_detection.ipynb` | Camera calibration, gradient + color thresholding, perspective transform, sliding-window polynomial fit | ✅ | ✅ |
| `MyRoadlaneDetection.ipynb` | U-Net convolutional neural network (semantic segmentation) | ✅ | ✅ (learned) |

---

## 1. Base pipeline — Canny + Hough transform
**File:** `Base_lane_lines_detection-checkpoint.ipynb`

The starting point of the project. A classic computer-vision pipeline built entirely with OpenCV, applied frame-by-frame to images and video:

1. **Grayscale conversion** — reduce the image to a single channel.
2. **Gaussian smoothing** — blur the image to suppress noise before edge detection.
3. **Canny edge detection** — extract strong intensity-gradient edges.
4. **Region-of-interest masking** — keep only a trapezoidal region of the frame (the road area) since lane lines only appear in the lower half of the image.
5. **Hough transform** — convert edge points into candidate line segments by voting in $(\rho, \theta)$ parameter space.
6. **Line filtering & extrapolation** — split segments into left/right lanes by slope, then fit and draw a single averaged/extrapolated line per side.

**Hyperparameters used:** Gaussian kernel size `5`; Canny thresholds `50/150`; Hough `rho=1`, `theta=π/180`, `threshold=15`, `min_line_len=10`, `max_line_gap=20`.

**Tested on:** `test_images/solidYellowLeft.jpg`, and the videos `solidWhiteRight.mp4`, `solidYellowLeft.mp4`, `challenge.mp4`.

**Limitation:** This pipeline works well for straight, well-lit lane markings but **breaks down on curved lines and under variable lighting/shadows** (explicitly demonstrated on the `challenge.mp4` video) — this shortcoming motivates the advanced approach below.

---

## 2. Advanced pipeline — camera calibration, thresholding & sliding window
**File:** `Advanced_lane_lines_detection.ipynb`

A more robust, classic-CV pipeline designed specifically to overcome the base pipeline's weaknesses (curvature and lighting), built up in stages:

### 2.1 Camera calibration & distortion correction
- Corrects **radial distortion** (parameters $k_1, k_2, k_3$) and **tangential distortion** (parameters $p_1, p_2$) introduced by the camera lens.
- Uses `cv2.findChessboardCorners()` on multiple chessboard images to collect object/image point correspondences, then `cv2.calibrateCamera()` to compute the camera matrix and distortion coefficients, and `cv2.undistort()` to correct new frames.

### 2.2 Perspective transform (bird's-eye view)
- Maps 4 source points to 4 destination points with `cv2.getPerspectiveTransform()` and `cv2.warpPerspective()`, first demonstrated on a stop-sign image, then applied to the road so the lane appears as if viewed from directly above — which straightens perspective distortion and makes curvature easy to measure.

### 2.3 The Sobel operator (gradient-based thresholding)
- **Absolute gradient** thresholding in x and y directions (`abs_sobel_thresh`).
- **Gradient magnitude** thresholding: $G=\sqrt{sobel_x^2+sobel_y^2}$ (`mag_thresh`).
- **Gradient direction** thresholding: $\theta=\arctan(sobel_y/sobel_x)$, isolating near-vertical edges typical of lane lines (`dir_thresh`).
- These are combined into a single gradient mask (`gradient_combined`).

### 2.4 Color space thresholding
- Compares RGB channels against the **HLS** color space, showing that the **S (saturation) channel** stays much more consistent under shadow/bright conditions than raw RGB channels, and does a strong job isolating lane pixels on its own.
- **`combine_gradient_and_color()`** merges the S-channel color threshold with the gradient-based threshold into one binary mask.

### 2.5 Histogram peaks & sliding-window polynomial fit
- Computes a histogram of activated pixels across the bottom half of the warped binary image; the two histogram peaks give the starting x-position of the left and right lanes.
- **`find_lane_pixels()`** walks 9 vertical sliding windows (margin 50 px, recentring after 50+ pixels) up the image to collect each lane's pixels.
- A **second-order polynomial** is fit to each lane (`np.polyfit`), producing the curved lane line.
- **`search_around_poly()`** provides a faster per-frame update for video: once a lane is found, subsequent frames search only within a margin (100 px) around the previous polynomial instead of re-running the full blind sliding-window search.

### 2.6 Full video pipeline
`process_image()` chains all of the above (threshold → warp → sliding window/poly fit → unwarp) and is applied to `test_videos/output_challenge.mp4` via `moviepy`.

---

## 3. Deep learning pipeline — U-Net semantic segmentation
**File:** `MyRoadlaneDetection.ipynb`

A neural-network alternative that learns lane appearance directly from labeled data rather than hand-crafted thresholds, built and trained on Google Colab (with Google Drive as the data source).

### 3.1 Data pipeline
- Source data: paired frames (`training/frames`) and lane masks (`training/lane-masks`) stored on Google Drive.
- A cleaning step removes duplicate images/masks (via content hashing) into `training/cleaned/image` and `training/cleaned/mask`.
- A custom Keras `Sequence`-based **`DataGenerator`** loads and batches image/mask pairs (resized to 256×256), with shuffling between epochs.
- Data is split 80/20 into train/validation sets with `train_test_split`.

### 3.2 Model — U-Net
- A standard **U-Net** encoder–decoder architecture (`unet_model`) implemented in `tensorflow.keras`:
  - **Encoder (down-sampling path):** 4 blocks of double `Conv2D` (64→128→256→512 filters) each followed by `MaxPooling2D` and `Dropout`.
  - **Bottleneck:** `Conv2D` with 1024 filters.
  - **Decoder (up-sampling path):** `UpSampling2D` + skip-connection `concatenate` with the matching encoder block, followed by double `Conv2D`, mirroring the encoder back down to the output mask.
- Compiled with the `adam` optimizer and `binary_crossentropy` loss (binary lane/not-lane segmentation), tracking `accuracy`.
- Trained for **20 epochs** with `batch_size=16`, and evaluated on the validation set (loss/accuracy plotted over epochs).

### 3.3 Inference on video
- **`apply_model_to_frame()`** resizes a frame to 256×256, runs the model, thresholds the predicted mask at 0.5, resizes it back to the original frame size, and overlays it on the frame with `cv2.addWeighted`.
- **`apply_model_to_video()`** applies this frame-by-frame to `challenge.mp4` and writes the annotated output to `challenge1.avi`.

---

## Tech stack across the project
- **Computer vision / classic CV:** OpenCV (`cv2`), NumPy, Matplotlib
- **Video I/O:** `moviepy`
- **Deep learning:** TensorFlow / Keras (U-Net), scikit-learn (`train_test_split`)
- **Environment:** Jupyter notebooks; the U-Net notebook is set up for Google Colab with Google Drive-mounted data

## Suggested repository structure
```
├── Base_lane_lines_detection-checkpoint.ipynb   # Stage 1: Canny + Hough transform
├── Advanced_lane_lines_detection.ipynb          # Stage 2: calibration, thresholding, sliding window
├── MyRoadlaneDetection.ipynb                    # Stage 3: U-Net deep learning segmentation
├── test_images/                                 # Sample calibration/lane images used by stages 1-2
├── test_videos/                                 # Input videos used by stages 1-2
├── test_videos_output/                          # Annotated output videos from stages 1-2
└── README.md
```

## Key takeaway
The three notebooks tell a progression story: the **base pipeline** proves the concept but only works on straight, well-lit lanes; the **advanced pipeline** fixes this with camera calibration, combined gradient/color thresholding and a perspective-corrected sliding-window polynomial fit, successfully handling curves and varying lighting; the **U-Net pipeline** explores replacing that hand-engineered pipeline with a learned segmentation model trained directly on labeled lane-mask data.
