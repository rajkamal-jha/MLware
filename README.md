# 🔍 Sherlock Files: Temporal Video Frame Ordering

### 📌 Project Overview
The **Sherlock Files** challenge (MLWare) is a deep learning task focused on **Temporal Reconstruction**. Given a set of randomly shuffled frames from short, fast-action video clips (5 to 150 frames), the goal is to predict the original chronological sequence. 

**Evaluation Metric:** Kendall's Tau ($\tau$), measuring the rank correlation of correctly ordered frame pairs.

---

## 🛠️ Phase 1: The Baseline Approach
My initial implementation focused on a **Pairwise Ranking Formulation**. 

*   **Feature Extraction:** Utilized a frozen `CLIP ViT-B/32` backbone to generate 512-dimensional embeddings per frame.
*   **Architecture:** A 4-layer Pairwise MLP with BatchNorm and Dropout.
*   **Logic:** The model was trained to predict whether Frame $i$ precedes Frame $j$. Final ordering was determined through a vote-aggregation strategy.
*   **Validation:** Implemented strict video-level splitting to prevent data leakage.

---

## 🔬 Critical Post-Mortem: Why the Baseline Hit a Wall
While the pipeline was architecturally sound, the Kaggle score was near zero. Through a detailed comparative analysis of top-performing solutions, I identified three fundamental flaws in the initial approach:

### 1. The "Appearance vs. Motion" Bottleneck
`CLIP` embeddings are trained on image-text pairs; they encode **semantic appearance** (e.g., "a person swimming"). In fast-action clips, every frame looks semantically similar. My model failed because it had no signal for **temporal direction**. 
*   **The Fix:** Winners used **Temporal Difference Features** ($clip[t] - clip[t-1]$) to encode the *change* in representation, effectively capturing Newtonian motion within the embedding space.

### 2. Local vs. Global Context
The Pairwise MLP only sees two frames at a time. It lacks the "Global Awareness" to know that a specific frame looks like an "Initial State" or a "Final State" relative to the rest of the video.
*   **The Fix:** Upgrading to a **Transformer Encoder** allows every frame to attend to every other frame via self-attention, learning the global trajectory of the action.

### 3. The "Positional Leakage" Trap
I discovered a subtle bug common in sequence tasks: if frames are cached in order, the model learns to "cheat" by using sequence indices rather than visual content. 
*   **The Fix:** Implementing **Shuffling Augmentation** during training to force the model to rely strictly on visual and physical cues.

---

## 🚀 Phase 2: The Rebuild Roadmap (In Progress)
I am currently rebuilding the architecture to incorporate the "Winning Recipe" identified during my analysis:

| Component | Upgrade Path |
| :--- | :--- |
| **Backbone** | Moving from `ViT-B/32` to `ViT-B/16` for finer spatial detail. |
| **Features** | Concatenating Raw Embeddings + Temporal Diffs + 8 Physics-based features (Entropy, Edge Density, etc.). |
| **Ranker** | Replacing MLP with a **4-layer Transformer Encoder** (8 Attention Heads). |
| **Training** | Implementing **Distance-Weighted Pairwise BCE Loss** to prioritize clearly separable frame pairs. |
| **Inference** | Adding **Test-Time Augmentation (TTA)** by processing sequences in both normal and reversed orders. |

---

## 📈 Key Learnings
This project was a masterclass in **Feature Engineering**. It taught me that no matter how complex the model, it will fail if the input features do not contain the specific "signal" (temporal motion) required for the task. I am now focusing on fine-tuning vision backbones to adapt generic spatial weights into task-specific temporal weights.

---
