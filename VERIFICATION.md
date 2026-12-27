# Rix-42M verification report

**Result — the local pipeline passed. The full training run and GPU measurements are outstanding.**

## What was exercised

| Check | Result |
|---|---|
| Test suite | 10 passed in 28.14 seconds on the final run |
| Model size | 41,955,840 unique parameters, tied embeddings, 512-token forward and backward pass |
| Data preparation | 100 real training stories and 20 validation stories fetched from the Hugging Face rows service, processed locally and decoded successfully |
| Live dataset loader | The pinned streaming source initialized with four training shards and one validation shard, each with a text column |
| Test cache | 18,389 training tokens and 3,864 validation tokens. The small sample populated only 3,099 of the 8,192 vocabulary slots |
| Single-process recovery | A small deterministic CPU model matched uninterrupted training tensor for tensor across a pause. A mismatched training budget was rejected |
| Two-process recovery | CPU Gloo workers trained, paused, resumed, synchronized and wrote a single final checkpoint with RNG state for both ranks |
| Failed save | An invalid replacement failed validation. The previous file remained unchanged |
| Export and generation | Reloaded FP16 SafeTensors and tokenizer, generated tokens with a KV cache, checked streamed chat generation and verified ZIP exclusions |
| Versioning and fine-tuning | Repeated completion was idempotent. A second run created v2. Chat fine-tuning left the v1 base weights unchanged. Removing the export from the test location and resuming regenerated identical weights |
| Evaluation | Ran token-weighted validation, eight paired continuation checks and three generation samples on a test model |
| Notebook | Schema validated, all 12 Python cells parsed, one training launch confirmed |
| Packaging | 22 files in rix-source.zip matched the source tree byte for byte and passed ZIP integrity checks |
| Static checks | Ruff lint and formatting passed on 21 Python files. Git whitespace checks and dependency compatibility passed |

## Full architecture smoke test

The actual 12-layer model trained for two CPU optimizer updates of 1,024 input positions each on the real sample. It saved, restarted, resumed at update two, validated on 3,577 prediction targets, replaced the single recovery file, exported to a versioned folder and reloaded for generation. All pilot outputs were temporary.

| Measured item | Value |
|---|---:|
| Final recovery checkpoint | 503,614,349 bytes |
| FP16 model.safetensors | 83,923,680 bytes |
| Step 1 training loss | 9.0920 |
| Step 2 training loss | 8.5387 |
| Final smoke validation loss | 8.1953 |

These measurements establish that the training and storage paths function. Two updates cannot establish language quality, reasoning ability, convergence, or a speedup.

A separate two-update comparison used 1,024 input positions per model. GPT-2 validation loss went from 9.1093 to 8.1875 and Rix from 9.1267 to 8.3942. This was a functional check. GPT-2 had the lower loss in that brief run. A longer controlled comparison is needed before claiming any quality advantage.

## Environment and remaining verification

Testing used Windows, Python 3.12.16, PyTorch 2.7.1 CPU, Transformers 4.57.6 and Datasets 4.8.5. The local CPU test environment is in `.venv-test`. Its Python installation is under `.venv-cache/python`. The laptop's GTX 1650 was visible to the driver, but the CUDA wheel download was too slow and was stopped. No GPU performance numbers were measured.

The complete TinyStories download, 500 million input-position run, T4 mixed precision, NCCL, actual batch selection, throughput, VRAM, GPU inference and fresh-session Kaggle recovery remain unverified. The notebook runs a temporary full-size two-update recovery check on both GPUs before a fresh run. Preserve the cache and checkpoint in saved notebook outputs for cross-session recovery.

No production model was created. The included ZIP contains the pipeline source. Persistent chat memory, LoRA, extended context and quantized deployment remain future work.
