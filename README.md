# Clinical Federated Learning with Dynamic INT8 Quantization and DP-SGD

An end-to-end framework implementing medical image classification (Pneumonia detection in Chest X-rays) using Federated Learning (FL). This project utilizes the **Flower FL framework** and simulates three isolated hospital nodes under a non-IID split. 

Key Features:
* **Dynamic INT8 Quantization:** Reduces communication payload size by **75%** while retaining high performance.
* **Differential Privacy (DP-SGD):** Uses PyTorch **Opacus** for per-sample clipping, noise addition, and cumulative per-client privacy accounting across rounds. Secure RNG is disabled by default for experimentation; enable it for production-grade randomness.
* **Adaptive Dropout Handling:** Server dynamically manages timeouts and grace periods depending on whether computationally heavy DP-SGD is enabled.

---

## 📁 Consolidated Project Layout

The repository is structured to separate code, results, dashboard, and datasets cleanly:

```
Federated-Learning/
├── data/                                 # Federated dataset splits
│   ├── hospital_A/                       # Hospital A split (train/test directories)
│   ├── hospital_B/
│   └── hospital_C/
├── federated_healthcare/
│   ├── dashboard/                        # Web visualization & results
│   │   ├── app.py                        # Streamlit dashboard
│   │   ├── classification_reports/       # Evaluation metric report text files
│   │   │   ├── classification_report_no_quantization.txt
│   │   │   └── classification_report_quantized.txt
│   │   ├── results/
│   │   │   ├── runs/<RUN_ID>/            # Isolated metrics, config, and client CSVs
│   │   │   └── active_runs/              # Dashboard pointers to latest mode runs
│   │   └── plots/                        # Output plots
│   │       ├── comparison_summary.md     # Comparative markdown table
│   │       ├── payload_reduction.png
│   │       ├── quantized/                # INT8 run plots
│   │       └── no_quantization/          # FP32 run plots
│   ├── models/                           # PyTorch model checkpoints
│   ├── split_data.py                     # Non-IID dataset splitter utility
│   └── src/                              # Source code directory
│       ├── client.py                     # FL client implementation (DP-SGD + INT8)
│       ├── server.py                     # FL server implementation (Adaptive Timeouts)
│       ├── evaluate.py                   # Global evaluation script
│       ├── graph.py                      # Chart & metrics compiler script
│       ├── model.py                      # ChestCNN PyTorch architecture (GPU memory optimized)
│       ├── quantization.py               # INT8 quantization utilities
│       ├── dropout_handler.py            # Adaptive dropout handler logic
│       └── utils.py                      # Data loading & helper utilities
├── .env                                  # Active environment config (ignored by git)
├── .env_example                          # Template for environment configuration
├── requirements.txt                      # Python dependencies (strict pinned versions)
└── Dockerfile                            # Container configuration (optional)
```

---

## 🔧 Environment Configuration (`.env`)

We use a `.env` file to globally toggle training options without manually typing parameters in multiple client/server terminals.

Template: [**`.env_example`**]

```ini
# Enable (1) or disable (0) INT8 Quantization during communication
USE_QUANTIZATION=1

# Enable (1) or disable (0) Differential Privacy (DP-SGD)
USE_DP=0

# DP Hyperparameters (Only active if USE_DP=1)
DP_NOISE_MULTIPLIER=1.0
DP_MAX_GRAD_NORM=1.0
DP_DELTA=1e-5
DP_ACCOUNTANT=prv

# Force training on CPU (1) or let it auto-detect GPU (0)
FORCE_CPU=0
```

For the first training run, no global checkpoint exists yet, so start with:

```bat
set TRAINING_MODE=fresh&& set TARGET_CLIENTS=3&& set MIN_CLIENTS=2&& python federated_healthcare\src\server.py
```

Use `TRAINING_MODE=warm_start` only after an approved global checkpoint has
been created, and set `INIT_MODEL_PATH` to that `.pth` file when needed.

To initialize your settings:
```bash
cp .env_example .env
```

---

## 📊 Dataset Splitter (`split_data.py`)

The [**`split_data.py`**] script reads your raw Chest X-ray train dataset directory and distributes the files to simulate a **non-IID (Independent and Identically Distributed)** data environment representing realistic clinical distributions:

* **Hospital A**: 1,000 NORMAL, 250 PNEUMONIA
* **Hospital B**: 250 NORMAL, 1,000 PNEUMONIA
* **Hospital C**: 500 NORMAL, 500 PNEUMONIA

### Usage
1. Configure `RAW_DATA_DIR` in `split_data.py` to point to your raw dataset path.
2. Run the script:
   ```bash
   python federated_healthcare/split_data.py
   ```

---

## 🚀 Setup & Execution

### 1. Installation
Ensure you have Python 3.11 installed. Create a virtual environment and install the pinned dependencies:

```bash
python -m venv venv
venv\Scripts\activate      # On Windows
source venv/bin/activate    # On Linux/macOS
pip install -r requirements.txt
```
venv\Scripts\activate
python -m pip uninstall -y torch torchvision torchaudio
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128


### 2. Running Federated Learning
Open 4 separate terminal windows:

* **Terminal 1: Server**
  ```bash
  venv\Scripts\Activate.bat
  set TARGET_CLIENTS=3&& set MIN_CLIENTS=2&& python federated_healthcare\src\server.py

  OR

  set TRAINING_MODE=fresh&& set TARGET_CLIENTS=3&& set MIN_CLIENTS=2&& python federated_healthcare\src\server.py
  ```
* **Terminal 2: Client A**
  ```bash
  venv\Scripts\Activate.bat
  set DATA_PATH=.\data\hospital_A&& set CLIENT_NAME=Hospital_A&& python federated_healthcare\src\client.py

  ```
* **Terminal 3: Client B**
  ```bash
  venv\Scripts\Activate.bat
  set DATA_PATH=.\data\hospital_B&& set CLIENT_NAME=Hospital_B&& python federated_healthcare\src\client.py

  ```
* **Terminal 4: Client C**
  ```bash
  venv\Scripts\Activate.bat
  set DATA_PATH=.\data\hospital_C&& set CLIENT_NAME=Hospital_C&& python federated_healthcare\src\client.py
  ```

## 🔄 Controlled Periodic Retraining

The system supports reproducible periodic retraining from the hospital folders generated by `split_data.py`. Run it from the repository root when preparing the data:

```cmd
python federated_healthcare\src\scripts\split_data.py
```

The generated folders are under the repository-root `data/` directory:

Each client uses the hospital folder created by `split_data.py`:
```
data/hospital_A/train/NORMAL/
data/hospital_A/train/PNEUMONIA/
data/hospital_B/train/NORMAL/
data/hospital_B/train/PNEUMONIA/
data/hospital_C/train/NORMAL/
data/hospital_C/train/PNEUMONIA/
```
On startup, each client makes deterministic, stratified train/validation/test subsets in memory from its local `train/` images. Keep `TRAIN_RATIO`, `VALIDATION_RATIO`, `TEST_RATIO`, and `SPLIT_SEED` the same across clients. There are no manifest files or dataset-version setting. Only clients need image data; the server receives model updates and aggregate metrics, never images.

### 3. Training Modes: Fresh vs Warm-Start

#### Fresh Initialisation (`TRAINING_MODE=fresh`)
- Initialises a new ChestCNN using `EXPERIMENT_SEED` (which defaults to `SPLIT_SEED`).
- Never initializes from an approved/global checkpoint; records a null parent checkpoint.
- Verifies the new weights differ from the approved, previous-approved, and current
  suffix checkpoint weights when those checkpoints are present.
- Saves `initial_model.pth` and all run artifacts under a unique run ID. Reusing an
  existing `RUN_ID` is rejected to protect prior results.

#### Warm-Start Retraining (`TRAINING_MODE=warm_start` — Default)
- Loads the approved global model from `INIT_MODEL_PATH` or `models/approved/global_model.pth`.
- Strictly verifies checkpoint existence, SHA-256 hash, architecture keys, and tensor shapes.
- With `ALLOW_RANDOM_FALLBACK=0`, the run stops immediately with a fatal error if the checkpoint is missing or invalid. Never silently falls back to random weights.

### 4. Periodic Retraining Workflow
1. **Initial Baseline Evaluation (Before Round 1)**: Connected clients evaluate the initial model on their local validation partitions and return metrics for aggregation; the server does not read image data.
2. **Round-Wise Validation**: In each federated round, the server aggregates client updates into a new candidate model. Clients evaluate this model on their validation partition in a single inference pass and return aggregate counts.
3. **Exact Checkpoint Selection**: The primary checkpoint criterion is pooled validation loss. When an improvement $\ge \text{MIN\_DELTA}$ (0.001) occurs, `best_model.pth` is saved atomically.
4. **Early Stopping**: If validation loss does not improve for `EARLY_STOPPING_PATIENCE` (5) consecutive rounds after `MIN_ROUNDS` (5), federated rounds stop cleanly.
5. **Final Independent Testing**: After training, the server reloads the exact
   `best_model.pth` selected by validation loss, distributes those parameters, and
   asks clients to evaluate their held-out test partitions; only metrics are returned.
6. **Model Approval & Rollback**: Evaluates candidate metrics against configurable experimental safeguards (`MODEL_MIN_ACCURACY=0.80`, `MODEL_MIN_PNEUMONIA_RECALL=0.85`). If approved, atomically promotes to `models/approved/global_model.pth` and archives the prior approved model to `models/approved/previous_global_model.pth`.
7. **Post-Training Unlearning**: The current unlearning workflow requires local hospital data, so the data-free server reports and skips this step when a client is quarantined. A client-side unlearning workflow is needed to enable it without server-side images.

Each run uses its own `models/runs/<RUN_ID>` and
`dashboard/results/runs/<RUN_ID>` directories. Client CSVs are stored beneath that
run directory and are never appended to a prior experiment. Dashboard readers follow
the active-run pointers while preserving access to legacy result directories. In DP
mode Opacus clips per-sample gradients, adds noise, and keeps one new accountant per
client process; epsilon accumulates over all local fit calls in that run. Secure RNG
is off by default, so reported epsilon does not itself guarantee cryptographically
secure randomness. Adam state is reset at the start of every local fit in both DP
and non-DP mode, so only model parameters are carried between federated rounds.

### 5. Controlled Fresh DP Comparison (Experiments A/B)

Use the same dataset, `SPLIT_SEED`, `EXPERIMENT_SEED`, architecture, preprocessing,
rounds, local epochs, batch size, client set, quantization, and evaluation settings.
Change only `USE_DP` between A and B (use a distinct `RUN_ID` for each output folder).
Choose a new `EXPERIMENT_SEED` not used by an earlier checkpoint; use that same seed
for both A and B. These are repeatable single-seed comparisons, not evidence of
statistical significance.

Set these values in `.env` for **Experiment A**:

```ini
TRAINING_MODE=fresh
INIT_MODEL_PATH=
RUN_ID=FL-A-20261202-01
EXPERIMENT_SEED=20261202
SPLIT_SEED=42
TRAIN_RATIO=0.70
VALIDATION_RATIO=0.15
TEST_RATIO=0.15
NUM_ROUNDS=10
MIN_ROUNDS=5
LOCAL_EPOCHS=2
BATCH_SIZE=4
LEARNING_RATE=0.001
TARGET_CLIENTS=3
MIN_CLIENTS=2
FORCE_CPU=0
EARLY_STOPPING_ENABLED=1
EARLY_STOPPING_PATIENCE=5
EARLY_STOPPING_MIN_DELTA=0.001
USE_QUANTIZATION=1
USE_DP=0
DP_NOISE_MULTIPLIER=1.0
DP_MAX_GRAD_NORM=1.0
DP_DELTA=1e-5
DP_ACCOUNTANT=prv
DROPOUT_HARD_DEADLINE=180
ROUND_TIMEOUT=1800
```

Launch one server and all three clients from separate PowerShell terminals at the
repository root:

```powershell
python federated_healthcare\src\server.py
python federated_healthcare\src\client.py  # CLIENT_NAME=Hospital_A, DATA_PATH=.\data\hospital_A
python federated_healthcare\src\client.py  # CLIENT_NAME=Hospital_B, DATA_PATH=.\data\hospital_B
python federated_healthcare\src\client.py  # CLIENT_NAME=Hospital_C, DATA_PATH=.\data\hospital_C
```

Set the client-specific values in each client terminal before launching it:

```powershell
$env:CLIENT_NAME = "Hospital_A"
$env:DATA_PATH = ".\data\hospital_A"
```

Repeat with `Hospital_B`/`.\data\hospital_B` and `Hospital_C`/`.\data\hospital_C`.
For **Experiment B**, keep the settings above unchanged except set
`RUN_ID=FL-B-20261202-01` and `USE_DP=1`. All four processes read `.env` at startup,
so stop the previous run before changing `.env`. DP runs log noise multiplier,
clipping norm, delta, batch/step counts, and cumulative epsilon. Compare the saved
run configurations and split counts to confirm that DP is the only training
configuration difference.

### 6. Launch Commands

#### Server Launch:
```bash
python federated_healthcare/src/server.py
```

#### Hospital Client Launches:
```bash
# Hospital A
set CLIENT_NAME=Hospital_A&& python federated_healthcare/src/client.py

# Hospital B
set CLIENT_NAME=Hospital_B&& python federated_healthcare/src/client.py

# Hospital C
set CLIENT_NAME=Hospital_C&& python federated_healthcare/src/client.py
```

#### Running Automated Tests:
```bash
python -m unittest discover -s federated_healthcare/src/tests
```

---

## 📈 Monitoring & Graphing

### 1. Real-Time Streamlit Dashboard
Launch the monitoring dashboard to observe training convergence in real-time:
```bash
streamlit run federated_healthcare/dashboard/app.py
```
### 2. Evaluating the Global Model
Evaluate the final global model checkpoint against the test set:
```bash
venv\Scripts\python.exe federated_healthcare\src\evaluate.py
```

### 3. Generating Analysis Graphs
Compile all raw CSV results into structured visualizations and a final comparison summary:
```bash
venv\Scripts\python.exe federated_healthcare\src\graph.py
```

---

## 🐳 Docker Support

You can package and containerize your FL node:

### 1. Build Docker Image
```bash
docker build -t federated-fl-node .
```

### 2. Run Container (e.g., Hospital A Node)
```bash
docker run -e CLIENT_NAME=Hospital_A -e DATA_PATH=/app/data/hospital_A -v $(pwd)/data:/app/data federated-fl-node
```

---

## 🔄 Git Workflow & Branching

Always perform development on a separate feature branch before pushing to the repository.

### 1. Clone the Repository
```bash
git clone <repository_url>
cd Federated-Learning
```

### 2. Create a Feature Branch
```bash
git checkout -b feature/restructure-and-quantization
```

### 3. Save Changes & Commit
```bash
git add .
git commit -m "feat: Restructure directory layout and enable consolidated results"
```

### 4. Push Branch to Remote
```bash
git push -u origin feature/restructure-and-quantization
```

### 5. Open a Pull Request
Go to your Git repository (e.g. GitHub/GitLab) and merge the feature branch into `main` after verification.



python federated_healthcare\src\server.py

set SERVER_ADDRESS=25.2.31.145:8080&& set CLIENT_NAME=Hospital_A&& set DATA_PATH=.\data\hospital_A&& python federated_healthcare\src\client.py

set SERVER_ADDRESS=25.2.31.145:8080&& set CLIENT_NAME=Hospital_B&& set DATA_PATH=.\data\hospital_B&& python federated_healthcare\src\client.py

set SERVER_ADDRESS=25.2.31.145:8080&& set CLIENT_NAME=Hospital_C&& set DATA_PATH=.\data\hospital_C&& python federated_healthcare\src\client.py


Implementation:

test 1:
TRAINING_MODE=fresh
RUN_ID=FL-A-20261202-02
USE_DP=1

test 2:
TRAINING_MODE=warm_start
RUN_ID=FL-A-20261202-04
USE_DP=1

python federated_healthcare\src\server.py
set CLIENT_NAME=Hospital_A&& set DATA_PATH=.\data\hospital_A&& python federated_healthcare\src\client.py
set CLIENT_NAME=Hospital_B&& set DATA_PATH=.\data\hospital_B&& python federated_healthcare\src\client.py
set CLIENT_NAME=Hospital_C&& set DATA_PATH=.\data\hospital_C&& python federated_healthcare\src\client.py


.\venv\Scripts\python.exe -m uvicorn webapp.main:app --reload --host 127.0.0.1 --port 8000

npm --prefix frontend run dev