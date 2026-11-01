# Adaptive Frame Sampling Optimization in Continuous Attendance monitoring for Efficient Attendance Monitoring

## Background

Fixed-point attendance systems verify attendance at a single point in time and do not confirm if that person stayed for the entire session. Continuous facial recognition for attendance offers a solution, but processing every frame from the camera increases compute resource usage since not all frames are required for recognition.

This research proposes a system that performs **adaptive frame sampling** to minimize resource usage while maintaining a high attendance score and recognition accuracy.

---

## Challenges & Suggested Solutions

### 1. High-Resolution Compute Bottlenecks
* **Challenge:** Processing full-resolution video frames (e.g., 1080p or 4K) introduces severe inference latency and "slow-motion" lag on CPU-based hardware.
* **Suggested Solution:** 
  * **Dynamic Resolution Scaling:** Downscale incoming frames to an optimized inference resolution (such as $960 \times 540$ or $1280 \times 720$) to drastically reduce pixel workload.
  * **Motion Pre-Filtering & Adaptive Sampling:** Apply temporal tracking to sample frames adaptively rather than blindly processing every frame.
  * **Temporal Coherency:** Once a face is detected and verified, you can track it using lightweight object tracking (like ByteTrack or SORT) for a few seconds rather than running heavy neural network inference on every single frame.

### 2. Edge-Case Detection Failures (Downward & Distant Faces)
* **Challenge:** Standard pre-trained face models struggle with non-frontal orientations, specifically people looking down at desks or sitting in distant rows.
* **Suggested Solution:** 
  * **Targeted Fine-Tuning (Transfer Learning):** Fine-tune the base YOLOv8-Face model using a custom dataset featuring diverse classroom/office layouts, extreme head angles, and varying distances.
  * **Data Augmentation:** Apply perspective distortions, scaling, and rotation during training to enhance model generalization for non-standard viewpoints.