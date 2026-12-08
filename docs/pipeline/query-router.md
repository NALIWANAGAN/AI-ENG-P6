# Query Complexity Router

Before running retrieval or spawning agents, every user query passes through a **Query Complexity Router** (`QueryRouter`) that selects the lightest pipeline capable of answering accurately. Running a local **INT8-quantized ONNX** zero-shot NLI transformer (`Xenova/bart-large-mnli`, `onnx/model_int8.onnx`) via `onnxruntime` keeps routing 100% open-source, free, and environment-agnostic while cutting RAM (~410 MB vs. ~1.6 GB FP32) and CPU latency sharply without requiring PyTorch at inference time.

```mermaid
flowchart LR
    Q["User Query"] --> G{"Greeting / Empty\nFast-Path?"}
    G -- "Yes (0 ms)" --> S["snapshot\n(Direct LLM)"]
    G -- "No" --> NLI["Local ONNX INT8 NLI\n(Xenova/bart-large-mnli)"]
    NLI --> C{"snapshot AND\nconf < 0.30?"}
    C -- "Yes (Safe Escalation)" --> R1["single_step\n(Hybrid RAG)"]
    C -- "No" --> Out{"Selected Route"}
    NLI -. "Runtime Error" .-> R1
    Out --> S
    Out --> R1
    Out --> R2["multi_step\n(RAG + Multi-File / Tools)"]
    Out --> R3["agentic\n(Workflows + Actions / HIL)"]
```

---

## 1. The Four Pipeline Tiers

**Source:** `src/rag/router/schema.py`, `src/rag/router/query_router.py`

Each candidate label is phrased as clean natural English (without enum prefixes or negations like `"requiring no documents"` that confuse NLI entailment) and paired with the template `"This user query is asking for {}."`:

| Route (`PipelineRoute`) | Candidate Hypothesis | Example Query |
| --- | --- | --- |
| **`snapshot`** | *general world knowledge, math, coding help, or everyday advice* | *"What is 25 * 4?"* |
| **`single_step`** | *information from an internal company policy, handbook, manual, or guide* | *"What's the company policy for remote work?"* |
| **`multi_step`** | *comparing or synthesizing changes across multiple documents, revisions, or external sources* | *"Compare the remote work policy from 2022 with the new 2024 revision"* |
| **`agentic`** | *executing a multi-step workflow, running code, creating files, or sending an email* | *"Search the latest policy for travel, write documentation and email it to me"* |

Every routing call returns a validated `RoutingDecision` containing `route`, clamped `confidence` (`0.0–1.0`), `reason` (the winning hypothesis or fallback explanation), `needs_clarification`, and `fallback_used`.

---

## 2. Deterministic Greeting Fast-Path

**Source:** `src/rag/router/query_router.py`, `public/greetings.txt`

Short greetings and pleasantries (loaded from `public/greetings.txt`) as well as empty inputs bypass the model completely (`0 ms`) and return `snapshot` with `confidence = 1.0`. Input punctuation and extra whitespace are normalized before matching.

---

## 3. Local ONNX INT8 Zero-Shot NLI (`OnnxZeroShotClassifier`)

**Source:** `src/rag/router/query_router.py`, `src/core/settings.py`

- **INT8 Quantized Weights (~4× Smaller):** Loads `onnx/model_int8.onnx` (~410 MB) from `Xenova/bart-large-mnli` via `huggingface_hub` and runs it in `onnxruntime.InferenceSession` with full graph optimizations—avoiding PyTorch's ~1.6 GB FP32 memory footprint.
- **Single Batched Forward Pass:** Tokenizes all four `(query, hypothesis)` pairs into a single batch (`batch_size=4`) and computes numerically stable softmax across the model's entailment logits (`multi_label=False`).
- **Cached Singleton + Non-Blocking Async:** The ONNX session is cached once per `(ROUTER_MODEL_NAME, ROUTER_ONNX_FILE)` with thread-safe locking (preferring `CUDAExecutionProvider` when available, otherwise `CPUExecutionProvider`), exposes `await router.warmup()`, and runs inference inside `asyncio.to_thread(...)` so FastAPI's event loop stays responsive.
- **Swappable via `.env`:** Changing `ROUTER_MODEL_NAME` and `ROUTER_ONNX_FILE` switches models without code changes (e.g., to distilled `onnx-community/distilbart-mnli-12-3-ONNX` for even faster CPU routing).

---

## 4. Confidence Gate and Resilient Fallback

**Source:** `src/rag/router/query_router.py`, `src/core/settings.py`

Misrouting is asymmetric: sending a general question to `single_step` is harmless because the calibrated reranker (`RERANKER_MIN_SCORE = 0.30`) returns zero chunks for off-topic queries, whereas sending an internal policy question to `snapshot` risks hallucination.

1. **4-Way Softmax Confidence Floor (`ROUTER_MIN_CONFIDENCE = 0.30`):** Because 4-class softmax spreads probability mass across four routes (random chance = `0.25`), `snapshot` predictions scoring below `0.30` escalate safely to `single_step` (`fallback_used = True`).
2. **Safe Failure Fallback:** If model loading or inference raises an unexpected error, the router logs the failure and defaults safely to `single_step` (`fallback_used = True`).

---

## 5. Future Optimizations (Phase 2 — After Real Traffic)

Once live production traffic accumulates real user queries and logged `RoutingDecision` records (300–500+ labeled examples):

1. **Fine-Tuned Fast CPU Classifier:** Fine-tune a lightweight encoder (such as **SetFit** on `BAAI/bge-small-en-v1.5` or an Apache-2.0 **ModernBERT / Ettin 32M** backbone) directly on logged 4-tier queries to drop CPU routing latency to ~10–30 ms while preserving accuracy.
2. **Distilled ONNX / GPU Acceleration:** Switching `ROUTER_MODEL_NAME` to a distilled INT8 ONNX NLI model or mounting a GPU (`CUDAExecutionProvider`) reduces per-query routing latency further with zero code changes.
3. **Model-Size Cost Tiering Inside Pipelines:** Pre-trained RouteLLM routers (`Tamarillo/prompt-complexity-router-tiny-en`) can sit *inside* a chosen pipeline to pick a weak vs. strong generator LLM without conflating cognitive difficulty with internal-KB or tool intent.
