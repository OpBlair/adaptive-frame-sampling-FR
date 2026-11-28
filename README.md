# Adaptive Frame Sampling Optimization in Continuous Attendance monitoring for Efficient Attendance Monitoring

## Background

Fixed-point attendance systems verify attendance at a single point in time and do not confirm if that person stayed for the entire session. Continuous facial recognition for attendance offers a solution, but processing every frame from the camera increases compute resource usage since not all frames are required for recognition.

This research proposes a system that performs **adaptive frame sampling** to minimize resource usage while maintaining a high attendance score and recognition accuracy.

---

## Key Features

- **Adaptive Frame Sampling:** Automatically adjusts sampling frequency based on temporal tracking and motion levels rather than processing every frame blindly.
- **Dynamic Resolution Scaling:** Downscales high-resolution inputs (1080p/4K) to optimized inference grids (e.g., $960 \times 540$ or $1280 \times 720$) to drastically reduce pixel workload.
- **Lightweight Object Tracking:** Combines YOLOv8-Face detection with multi-object trackers (like ByteTrack/SORT) to maintain identity continuity across frames without heavy neural network inference on every tick.
- **Edge-Case Fine-Tuning:** Custom-trained base models optimized for non-frontal orientations, downward gazes (laptop usage), and distant rows in lecture halls or offices.

---

## Challenges & Suggested Solutions

### 1. High-Resolution Compute Bottlenecks
* **Challenge:** Processing full-resolution video frames (e.g., 1080p or 4K) introduces severe inference latency and "slow-motion" lag on CPU-based hardware.
* **Suggested Solutions:** 
  * **Dynamic Resolution Scaling:** Downscale incoming frames to an optimized inference resolution ($960 \times 540$ or $1280 \times 720$) to drastically reduce pixel workload.
  * **Motion Pre-Filtering & Adaptive Sampling:** Apply temporal tracking to sample frames adaptively rather than blindly processing every frame.
  * **Temporal Coherency:** Once a face is detected and verified, track it using lightweight object tracking (like ByteTrack or SORT) for a few seconds rather than running heavy neural network inference on every single frame.

### 2. Edge-Case Detection Failures (Downward & Distant Faces)
* **Challenge:** Standard pre-trained face models struggle with non-frontal orientations, specifically people looking down at desks or sitting in distant rows.
* **Suggested Solutions:** 
  * **Targeted Fine-Tuning (Transfer Learning):** Fine-tune the base YOLOv8-Face model using a custom dataset featuring diverse classroom/office layouts, extreme head angles, and varying distances.
  * **Data Augmentation:** Apply perspective distortions, scaling, and rotation during training to enhance model generalization for non-standard viewpoints.

---

## Challenges & Solutions Overview

| Challenge | Impact | Proposed Solution |
| :--- | :--- | :--- |
| **High-Resolution Bottlenecks** | Severe inference latency and CPU lag on 1080p/4K feeds. | **Dynamic resolution scaling** + **ByteTrack temporal tracking** to skip redundant frames. |
| **Distant Faces ($<30$ px)** | High error rates and failure to detect people in back rows. | **Inference tiling (grid-slicing)** and strict minimum pixel-footprint filters. |
| **Downward Gazes & Extreme Angles** | Standard face models fail when individuals look down at desks. | **Transfer learning / fine-tuning** YOLOv8-Face using multi-angle dataset augmentations. |
| **Hardware Throttling** | Overheating and frame drops on edge devices (e.g., Jetson Nano/Local PCs). | **Dynamic sampling throttling** during low-activity intervals. |

---

## Considerations & Confidence Thresholds

To maintain a balance between false positives and false negatives, the system addresses specific operational expectations:

### 1. Recognizing Distant Faces
* Handling individuals in back rows where faces occupy minimal pixels ($<30$ px) requires inference grid-slicing and strict minimum footprint filters to prevent noisy recognition attempts.

### 2. Confidence Scores & Thresholds
The system implements a two-tier verification threshold:
* **Detection Threshold (YOLOv8-Face):** Bounding box confidence set between `0.45` and `0.60`.
* **Recognition Threshold (Cosine Similarity):** Match score $> 0.45$ for immediate validation, with a "Zone of Uncertainty" ($0.30 - 0.40$) requiring temporal multi-frame confirmation.

### 3. User Expectations & Drawbacks
* **Probabilistic Attendance:** Users should expect attendance logged via session duration percentages rather than instantaneous 100% snapshots.
* **Failure Modes:** Potential drop-offs occur during severe backlighting (silhouette effect), heavy occlusions (masks, hoodies), and extreme downward head angles requiring ongoing fine-tuning.

### Dataset for evaluating model performance on distant faces
SCface_database; acquired from kaggle