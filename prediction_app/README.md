# Standalone hospital prediction application

This is a local PySide6 desktop application. It runs `ChestCNN` inference on the
hospital computer; X-ray images and prediction results are never sent to the
federated server. Results are research predictions, not clinical diagnoses.

## Install

Use Python 3.11 with an NVIDIA driver compatible with CUDA 12.8. The app
requirements pin the PyTorch CUDA 12.8 wheels listed below:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r prediction_app\requirements.txt
```

For a CPU-only hospital, change the extra index URL to
`https://download.pytorch.org/whl/cpu` and change the three PyTorch wheel tags
from `+cu128` to `+cpu`. Setting `device_preference` to `cpu` selects CPU
inference but does not change which PyTorch wheel is installed.

The app imports the existing `ChestCNN` from `federated_healthcare/src/model.py`.
Run it from the repository root:

```powershell
python -m prediction_app.app
```

The receiver starts with the desktop app. Local prediction and model management
continue to work if the VPN or central server is offline.

## Model compatibility and preprocessing

The loader supports both the repository's raw model `state_dict` checkpoints
and its wrapped `{state_dict, metadata, timestamp}` checkpoints, and strictly
checks parameter names and shapes against `ChestCNN`. It does not initialize a
replacement model for invalid checkpoints. The project's quantized client
updates are dequantized before the server writes its `.pth` checkpoint, so no
separate inference-time quantization reconstruction is needed. Differential
privacy is part of training only.

Inference reproduces evaluation preprocessing: grayscale, resize to 128x128,
then `ToTensor()` with no normalization. Output logits are converted to
probabilities with softmax. Class index 0 is `NORMAL`; index 1 is `PNEUMONIA`.

## Default model files

Manually place the following trained checkpoints in `prediction_app/models/`:

1. `global_model_a_pure.pth` — pure model.
2. `global_model_b_quantized.pth` — quantized model.
3. `global_model_c_dp.pth` — quantized model trained with differential privacy.

These are not distributed by the sender. The application discovers `.pth` files
in both `prediction_app/models/` and `prediction_app/models/received/`, validates
them against the repository's `ChestCNN`, and only then lists them. Use **Add
Model** to import another compatible `.pth` file. Invalid formats and
architectures are rejected with an explanation.

## Hamachi receiver configuration

On first launch, the app creates `prediction_app/config.json` with a
cryptographically random `transfer_secret`. Keep this file private. The secret
is used for challenge-response authentication and is never sent as plaintext.
Copy the same secret to the central server's configuration.

The receiver defaults to `0.0.0.0:8765`. Set `receiver_host` and
`receiver_port` in `config.json` as needed. Ensure the hospital machine's
firewall permits inbound TCP on that port only from the Hamachi network, and
that each hospital is reachable using its Hamachi IPv4 address. Configure
`device_preference` as `auto`, `cpu`, or `cuda`.

The sender's `hospital_ips` list contains the participating hospitals' Hamachi
IP addresses. Example:

```json
{
  "receiver_port": 8765,
  "hospital_ips": ["25.10.20.30", "25.10.20.31"],
  "transfer_secret": "paste-the-same-generated-secret-here"
}
```

Keep all other settings from `config.example.json`. Each hospital uses the same
secret configured on the sender. Do not commit `config.json` or share it outside
the participating sites.

### Optional TLS

Application authentication and SHA-256 integrity verification are always used.
For transport confidentiality, enable TLS in each receiver's config and set
`certificate` and `private_key` to a certificate whose subject alternative name
includes the hospital's Hamachi IP. On the central server set `tls.enabled` to
`true` and `tls.ca_certificate` to the trusted certificate/CA file. The sender
validates the receiver certificate and hostname; it does not disable TLS
verification as a fallback.

## Server-to-hospital model transfer

1. Start the prediction app at each hospital and confirm it reports the
   configured receiver port.
2. Configure `prediction_app/config.json` on the training server with the
   hospitals' Hamachi IP addresses, receiver port, shared secret, and optional
   TLS trust file.
3. After the final round's validation-selected checkpoint is saved, the existing
   federated server invokes `prediction_app/server_sender.py` for
   `final_selected_model.pth`. Intermediate round checkpoints are not sent.
   The sender retries unreachable hospitals, reports each result, and writes
   `prediction_app/delivery.log`. Delivery failures do not fail the completed
   training run.
4. To test delivery manually without starting training, use a compatible
   checkpoint:

   ```powershell
   python prediction_app\server_sender.py `
     --model federated_healthcare\models\runs\<run_id>\final_selected_model.pth `
     --config prediction_app\config.json
   ```

The hospital writes incoming bytes to a temporary `.part` file, checks the
declared size and SHA-256 checksum, validates the checkpoint, then atomically
moves it to `models/received/` under a unique filename. The dropdown refreshes
automatically. Interrupted, corrupted, invalid, or duplicate transfers do not
overwrite existing model files.

## Tests

Run the focused prediction and transfer tests from the repository root:

```powershell
python -m unittest discover -s prediction_app\tests -p "test_*.py"
```

The automated tests use temporary checkpoints and a loopback TCP receiver. The
three default models, actual Hamachi routing, firewall rules, and CUDA execution
must be verified at the participating sites.

## Existing training file modified

- `federated_healthcare/src/server.py` — invokes the standalone sender only after
  `final_selected_model.pth` has been persisted and the run has been finalized.
  Delivery errors are logged without changing federated learning behavior.

The app's `.gitignore` keeps its generated secret-bearing `config.json`, delivery
log, and locally placed model files out of version control.
