# AGENTS.md — AzizVision (T3 Gemstone Challenge · Edge AI)

Authoritative engineering contract for AI coding agents and contributors working on **`I-Like-Neural-Nets/AzizVision`** (fork of `t3gemstone/challenge-01`). Follow every rule strictly to prevent TIDL incompatibilities, CI failures, or competition disqualification.

---

## 1. Competition Overview, Hardware & Schedule

- **Competition:** T3 Gemstone Challenge — Edge AI (`challenge-01`)
- **Upstream / Fork / Team Dir:** `t3gemstone/challenge-01` -> `I-Like-Neural-Nets/AzizVision` -> `takimlar/azizvision/`
- **Official Docs:**
  - Spec PDF: `https://cdn.t3kys.com/media/uploads/2026/12/04/J4bQqry8vLltS0VfSmDe2QBpabTC2WSx.pdf`
  - Evaluation Guide: `https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/evaluation`
  - Test-Set Formats: `https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats.md`
  - Portal & Forum: `https://t3gemstone.org/tr/competitions` · `https://community.t3gemstone.org`
- **Deadlines (Europe/Istanbul — TSİ):**
  - **Initial Submission & Application:** 20 Dec 2026, 23:59 TSİ (public repo + 30–90 s live demo YouTube link)
  - **Top-10 Finalists:** 27 Dec 2026 | **Final Submission:** 21 Jan 2027, 23:59 TSİ | **Final Day:** 23 Jan 2027
- **Reference Board & OS:**
  - **T3 Gemstone O1** (TI AM67A / J722S: 4× Cortex-A53, 2× C7x DSP + MMA = 4 TOPS INT8, VPU, ISP, DMPAC, onboard `ICM-20948` IMU).
  - **OS / SDK:** **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04)** + **`t3-gem-o1-edgeai 11.0`** (`edgeai-tidl-tools 11_00_06_00`).
  - **Execution Mandate:** 100% local offline inference on T3-GEM-O1 (no external accelerator, cloud, or remote server). Use **Minimal** (`o1-02`), not Desktop, for official benchmarking.

---

## 2. Project Architecture — Street-Side Proactive Pedestrian–Vehicle Warning

### 2.1 Use Case & Differentiator
**AzizVision** runs on a fixed street-side / crosswalk camera to warn *before* a pedestrian steps in front of an oncoming vehicle.
- Unlike reactive bounding-box systems (NAVIBox, PAVE, ORBRO), AzizVision forecasts a pedestrian's **17-keypoint 2D future skeleton ("green ghost skeleton") at +0.5 s, +1.0 s, and +2.0 s** + calibrated uncertainty alongside oncoming **vehicle trajectories**, triggering a **proactive Time-to-Collision (TTC) warning** while the pedestrian is still turning/leaning at the curb — completely offline on a single 4 TOPS T3-GEM-O1 board.

### 2.2 End-to-End Pipeline & Exact Tensor Contracts
1. **Stage 1A — Pedestrian Pose (`src/poz_motoru.py` · C7x/MMA · TIDL 11.0):**
   - Model: `YOLOX-s-human-pose-ti-lite` (`ONR-KD-7060`), input `640x640 uint8` with in-graph `Cast(UINT8 -> FLOAT)`. Output: `[bbox(x1,y1,x2,y2), score, 17 x (kx, ky, kp_conf)]`.
   - NMS & keypoint decoding run inside C7x via `yolox_s_pose_640.prototxt`; INT8 backbone + **16-bit mixed precision** on first `Conv` and 3-scale detection/keypoint heads. Mask keypoints with `kp_conf < 0.30`.
2. **Stage 1B — Oncoming Vehicle Detection (`src/arac_motoru.py` · C7x/MMA · TIDL 11.0):**
   - Model: `YOLOX-nano-lite` or `YOLOX-tiny-lite`, input `416x416 uint8`, NMS in graph. Classes: `car, bus, truck, motorcycle, bicycle`. Runs on the second C7x core (or interleaved in Phase 1).
3. **Tracking & Normalization (`src/takipci.py` · CPU):**
   - ByteTrack / IoU multi-object tracker maintaining a `T=20` frame sliding window (1.0 s @ 20 FPS) per pedestrian and per vehicle.
   - Pedestrian hip-root `r_t = (left_hip + right_hip) / 2`, median torso scale `s_t = ||shoulder_mid - hip_mid||`, normalized local pose `p_t = (k_t - r_t) / s_t` in `R^(17x2)` (`C=34`).
4. **Stage 2A — Global Root & Vehicle Trajectory (`src/ongoru.py` · CPU, <0.2 ms):**
   - **Singer (damped-acceleration / Ornstein–Uhlenbeck) Kalman Filter** (`da/dt = -alpha * a + w`, `alpha in [1.5, 2.5] s^-1`) for both pedestrian root `r_hat(t+dt)` and rigid vehicle bottom-center/box trajectory, outputting 1-sigma uncertainty `(sigma_x, sigma_y)`.
5. **Stage 2B — Custom-Trained 2D Pose Forecaster (`training/model_simlpe.py` · C7x/MMA · TIDL 11.0):**
   - Architecture: **2D `siMLPe` / DCT-MLP** (~120K–160K params, ~0.5 MB FP32 ONNX, ~160 KB INT8 TIDL).
   - Horizon: `T=20` history + `N=40` future (2.0 s @ 20 FPS) -> `M=60`, last-frame padding + truncated DCT (`K=24` low-frequency coeffs).
   - **Exact I/O Tensor Shape:** Input `(1, 34, 1, 24)` DCT tensor -> Output residual `delta_p_hat` `(1, 34, 1, 24)` -> IDCT to future offsets.
   - **TIDL Op Constraint:** Strictly 4D NCHW (`Conv2d 1x1`, `BatchNorm2d`, `ReLU`, residual `Add`; depthwise `Conv2d(1, 24)` optional to avoid `Transpose`). **ZERO RNN/LSTM/GRU/Transformer/Attention** -> single 100% C7x subgraph.
   - **Physics-Informed Loss:** `L = L_pos + 0.5 * L_vel + 0.3 * L_bone + 0.1 * L_acc`. Trained on open-licensed 3D->2D motion datasets (AMASS / Human3.6M / CMU MoCap / Penn Action) with horizontal flip, speed scaling (`0.75x–1.30x`), synthetic Gaussian pose noise, and 5% random keypoint dropout.
6. **Stage 3 — Kinematic Projection & Street TTC Engine (`src/ongoru.py`, `src/guvenlik.py` · CPU, <0.5 ms):**
   - Tree-ordered **bone-length projection** preserving each pedestrian's median bone lengths (**target: 0.0% bone-length error**) + max joint-velocity clamp.
   - Conformal `q90(h)` uncertainty scaling loaded from `model/kalibrasyon.json`.
   - Roadway homography / curb-to-lane polygon intersection between predicted pedestrian green ghost skeleton (feet/root + uncertainty) and predicted oncoming vehicle swept box at `h in {0.5, 1.0, 2.0} s` -> **TTC early warning** + live 1 s delayed ghost trail for visual verification.

---

## 3. Exact Directory Layout & Protected Upstream Paths

**DO NOT MODIFY upstream files:** `olcum/`, `sablon/`, `takimlar/ornek-takim/`, `.github/`, `.meta/`, root `README.md`.

All project files MUST live under `takimlar/azizvision/`:
```text
takimlar/azizvision/
├── LICENSE                       # MIT (keep exact body, fill [takım adı] only)
├── README.md                     # Turkish doc; keep all template ## headings
├── apt.txt                       # Empty or pkg=full-version
├── requirements.txt              # Empty or pkg==version (NEVER list onnxruntime)
├── degerlendir.sh                # Offline end-to-end eval -> $CIKTI_DIZINI/sonuc.json
├── docs/                         # TEKNIK_TASARIM.md, duzenek.jpg, mimari.png
├── model/
│   ├── yolox_s_pose_640.onnx     # Stage 1A uint8 pose ONNX (or indir.txt + SHA256)
│   ├── yolox_s_pose_640.prototxt # TIDL meta-arch (17 keypoints + NMS)
│   ├── yolox_pose_tidl/          # TIDL 11_00_06_00 artifacts
│   ├── yolox_nano_veh_416.onnx   # Stage 1B uint8 vehicle ONNX (or indir.txt)
│   ├── yolox_veh_tidl/           # TIDL 11_00_06_00 artifacts
│   ├── simlpe_2d.onnx            # Stage 2B custom 2D DCT-MLP (~500 KB)
│   ├── simlpe_2d_tidl/           # TIDL 11_00_06_00 artifacts
│   └── kalibrasyon.json          # Conformal q90 thresholds & median scales
├── src/
│   ├── poz_motoru.py             # YOLOX-Pose ONNX/TIDL wrapper + letterbox/decode
│   ├── arac_motoru.py            # Vehicle detector ONNX/TIDL wrapper
│   ├── takipci.py                # Multi-person & vehicle tracker + T=20 buffer
│   ├── ongoru.py                 # Singer Kalman + DCT-MLP + bone projection
│   ├── guvenlik.py               # Roadway homography + pedestrian-vehicle TTC logic
│   ├── degerlendir.py            # Offline test-seti eval + 4-way ablation + sonuc.json
│   └── canli.py                  # Live camera + green ghost skeleton + TTC alert HUD
├── training/
│   ├── veri_hazirla.py           # Motion dataset windowing + DCT prep
│   ├── model_simlpe.py           # TIDL-safe 4D Conv1x1 2D DCT-MLP PyTorch model
│   ├── egit_ongorucu.py          # Physics-informed training + ONNX export
│   ├── kalibre_et.py             # Validation conformal q90 calibration -> kalibrasyon.json
│   └── tidl_derle.py             # edgeai-tidl-tools 11_00_06_00 compile + allowedNode report
├── tests/                        # Unit tests (Singer Kalman, DCT/IDCT, bone proj, TTC)
└── test-seti/                    # Disjoint anonymized street/crosswalk sequences (<=500 frames)
    ├── README.md                 # Schema, license, consent & blur statement
    ├── meta.json                 # FPS (20), horizons [0.5, 1.0, 2.0], lane polygons
    └── diziler/dizi_001..006/    # 0001.jpg..0080.jpg + etiketler.json (GT pose, vehicle, TTC)
```

---

## 4. Test-Set Schema, `sonuc.json` Contract & Mandatory Ablation

- **`test-seti/` Target:** 5–6 unseen real sequences × ~80 frames = **~400–480 JPGs** (640×360 or 640×480, ~15–25 MB, strictly `<=500` samples) covering: normal curb walking & stopping, sudden step-into-lane before oncoming car, turning/acceleration, and multi-pedestrian crossing.
- **`$CIKTI_DIZINI/sonuc.json` Contract (required by `olcum/calistir.py`):**
```json
{
  "metrik_adi": "N-MPJPE@1.0s",
  "metrik_degeri": 0.241,
  "fps": 28.5,
  "gecikme_ort_ms": 35.1,
  "gecikme_p95_ms": 39.8,
  "ornek_sayisi": 420,
  "ek_metrikler": {
    "n_mpjpe_0.5s": 0.132,
    "n_mpjpe_1.0s": 0.241,
    "n_mpjpe_2.0s": 0.418,
    "root_fde_1.0s": 0.195,
    "taban_zero_vel_1.0s": 0.485,
    "taban_kalman_1.0s": 0.312,
    "bone_len_err_pct": 0.0,
    "ttc_warning_f1": 0.91,
    "ttc_lead_time_s": 0.85,
    "tidl_c7x_fps": 28.5,
    "cpu_only_fps": 1.6
  }
}
```
- **Mandatory 4-Way Ablation (report in `takimlar/azizvision/README.md`):** Compare on the exact same `test-seti/`: (1) Zero-Velocity, (2) Singer Kalman only, (3) 2D DCT-MLP only, (4) **AzizVision Hybrid (Kalman + DCT-MLP + Bone Projection)** across `@0.5s / @1.0s / @2.0s`, `bone_len_err_pct`, and O1 FPS.

---

## 5. Critical TIDL 11.0, Dependency & Runtime Rules

1. **TIDL Compiler Lock:** Compile ONLY with **`edgeai-tidl-tools 11_00_06_00`**. `11_00_08_00` fails on board with `TIVX_CMD_NODE_CREATE failed`.
2. **Never Shadow TI `onnxruntime`:** NEVER list `onnxruntime` in `requirements.txt` (overwrites TI `TIDLExecutionProvider`). Do not reinstall reference-OS `numpy` or `opencv`.
3. **Strict Pinning:** `requirements.txt` -> `pkg==version`; `apt.txt` -> `pkg=full-version` (leave empty if reference OS suffices).
4. **100% Offline Runtime:** `olcum/calistir.py` sources `/opt/t3-edgeai-env` and runs `degerlendir.sh` inside network-isolated `unshare`. Zero network calls allowed.
5. **Provider Fallback & Profiling:** Default to `TIDLExecutionProvider`, support `--cpu` / `CPUExecutionProvider` cleanly, log active provider, and report C7x vs CPU node counts from `allowedNode.txt` in `README.md`.
6. **`model/indir.txt` Format:** Exactly 3 fields per line: `<filename> <https://huggingface.co/... or https://www.kaggle.com/...> <sha256>`.
7. **Delivery Phases:** Ship a rock-solid, tested core by **20 Dec 2026**; reserve heavy extras (dual-C7x parallel tuning, VPU H.264 event recording, optional `ICM-20948` IMU camera-shake compensation) for the **Final Phase (27 Dec -> 21 Jan)** if time is tight.

---

## 6. Verification & Testing Commands

```bash
# 1. Structural & compliance audit (must be 0 errors, 0 warnings)
python3 olcum/kontrol.py --takim azizvision

# 2. Unit tests (Singer Kalman, DCT/IDCT, bone-length invariance, TTC)
python3 -m pytest takimlar/azizvision/tests/

# 3. Local CPU smoke test
TEST_SETI=takimlar/azizvision/test-seti CIKTI_DIZINI=/tmp/azizvision_out \
  bash takimlar/azizvision/degerlendir.sh

# 4. Official offline on-board benchmark (T3-GEM-O1 Minimal v2026.1)
sudo python3 olcum/calistir.py --takim azizvision
```

---

## 7. Competition Compliance (Articles 4, 5, 8 — Disqualification Rules)

- **Civilian Safety Only (Art. 8):** Exclusively civilian street-side / crosswalk pedestrian–vehicle collision warning. Never add content for harm, deception, unauthorized surveillance, or weaponized/targeting use.
- **Zero PII (Art. 8):** No identifiable faces, license plates, or personal data in repo, `test-seti/`, `docs/`, or demo video. **Blur all faces and license plates** before committing.
- **Strict Under-18 Ban (Art. 8):** Never include anyone under 18 — **even with parental consent**. Record `test-seti/` and live demo strictly with consenting adult volunteers and team/plate-obscured vehicles in a controlled street or parking area.
- **Zero Data Leakage & Naming (Art. 5):** `test-seti/` scenes/people must be 100% unseen in training; filenames must match `[a-z0-9_-]`.
- **Live Demo (Art. 5):** 30–90 s single continuous unedited shot on T3-GEM-O1 showing board, camera, offline state, live green ghost skeleton + vehicle TTC warning in an unseen real scene.
- **Docs, Licenses & AI Disclosure (Art. 4):** Keep all template `##` headings in Turkish `takimlar/azizvision/README.md`, keep MIT `LICENSE` intact, list third-party licenses, disclose AI tools used, enable `takim-kontrolu.yml` in fork Actions, and ensure all members join `https://community.t3gemstone.org`.

---

## 8. Git & Agent Workflow Rules

- **Explicit Approval Required for Git Writes:** NEVER run `git commit`, `git push`, `git pull`, `git rebase`, or `git merge` unless explicitly instructed by the user.
- **Branching & Commits:** Work on `feat/<slug>`, `fix/<slug>`, or `devin/<ts>-<slug>`; never force-push to `main`; use `azizvision: <short summary>`.
- **Security:** Never commit tokens, SSH keys, secrets, virtualenvs, or temp files; never execute untrusted third-party or competitor repo code.
