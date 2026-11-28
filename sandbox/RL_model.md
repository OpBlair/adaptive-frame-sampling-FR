# Formal MDP(Markov Decision Process) Formulation for Adaptive Frame Sampling Optimization in Edge Face Recognition

$\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$, where:
M = (S, A, P, R, Y(gamma)), where:

1. State Space(S):
At any given frame $t$, the agent evaluates the current system and environment state $s_t \in \mathcal{S}$. To keep inference overhead near zero on your CPU, the state vector consists of three lightweight features:
    Motion Magnitude ($\Delta_t$): The average absolute pixel difference between frame $t$ and frame $t-1$: 
        $$\Delta_t = \frac{1}{HW} \sum_{i=1}^{H} \sum_{j=1}^{W} \vert{}I_t(i,j) - I_{t-1}(i,j)\vert{}$$
        Discretized into bins: $\Delta_t \in \{\text{Low}, \text{Medium}, \text{High}\}$.
    Temporal Tracking Age ($\tau_t$): The number of elapsed frames since the last full recognition pipeline (YOLO + FaceNet) was executed.
    Face Presence Flag ($f_t \in \{0, 1\}$): A binary indicator of whether a face was successfully detected and tracked in the previous active frame.
Thus, a state is represented as $s_t = (\Delta_t, \tau_t, f_t)$.

2. Action Space ($\mathcal{A}$):
The agent chooses a computational tier $a_t \in \mathcal{A}$ for the current frame, directly regulating resource consumption on the CPU:
    $a_t = 0$ (Skip Frame): Zero deep learning inference; reuses cached bounding boxes and identity embeddings. (Min compute, Max FPS).
    $a_t = 1$ (Detect-Only): Runs lightweight YOLOv8-face detection to update bounding box coordinates; skips heavy FaceNet embedding extraction. (Moderate compute).
    $a_t = 2$ (Full Pipeline): Executes YOLOv8-face detection followed by InceptionResnetV1 embedding extraction and cosine similarity matching. (Max compute, High accuracy).

3. Transition Dynamics ($\mathcal{P}$)
The transition probability $P(s_{t+1} \vert{} s_t, a_t)$ represents how the video stream changes based on the user's physical movement and the action chosen. Because video environments are non-stationary and external to our system, our RL approach is model-free—meaning the agent doesn't need to mathematically predict how people walk into a room; it learns optimal behavior purely through sample experience.

4. The Reward Function ($\mathcal{R}(s_t, a_t)$)
The reward function is the core of the research design. It mathematically encodes the multi-objective trade-off between identity accuracy and processing latency (CPU utilization): $$\mathcal{R}(s_t, a_t) = R_{\text{accuracy}}(s_t, a_t) - \lambda \cdot C(a_t) - \beta \cdot P_{\text{miss}}(s_t, a_t)$$

Where:
    $R_{\text{accuracy}}$: Positive reward (+2.5) granted for a successful high-confidence identity match when a target is present.
    $C(a_t)$: Computational cost penalty proportional to the execution time of action $a_t$ on the Intel i5 CPU ($C(0) = 0$, $C(1) = 0.4$, $C(2) = 1.0$).
    $\lambda$: A weighting hyperparameter balancing throughput importance against accuracy.
    $P_{\text{miss}}$: A severe penalty (-3.0) applied if the agent chooses $a_t = 0$ (Skip) while a face is actively moving into the frame.

5. Optimization Objective
The goal of the RL agent is to learn an optimal policy $\pi^*: \mathcal{S} \to \mathcal{A}$ that maximizes the expected cumulative discounted reward over a video sequence:
    $$\pi^* = \arg\max_{\pi} \mathbb{E}_{\pi} \left[ \sum_{t=0}^{T} \gamma^t \mathcal{R}(s_t, \pi(s_t)) \right]$$
    
where $\gamma \in (0, 1)$ is the discount factor.
    

## What the RL agent can actually decide
- Next sampling interval.
- Which YOLO confidence to use.
- Which video frames to resize.
- Whether a detected face is a known person.

## Caching YOLO + FaceNet outputs before training.
