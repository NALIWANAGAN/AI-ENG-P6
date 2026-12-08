import asyncio
import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

from core.settings import settings
from rag.router.schema import PipelineRoute, RoutingDecision

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_PUNCT_STRIP_RE = re.compile(r"^[\s!?.:;,'\"-]+|[\s!?.:;,'\"-]+$")
_WHITESPACE_RE = re.compile(r"\s+")

HYPOTHESIS_TEMPLATE = "This user query is asking for {}."

ROUTE_LABELS: dict[str, PipelineRoute] = {
    "general world knowledge, math, coding help, or everyday advice": PipelineRoute.SNAPSHOT,
    "information from an internal company policy, handbook, manual, or guide": PipelineRoute.SINGLE_STEP,
    "comparing or synthesizing changes across multiple documents, revisions, or external sources": PipelineRoute.MULTI_STEP,
    "executing a multi-step workflow, running code, creating files, or sending an email": PipelineRoute.AGENTIC,
}
CANDIDATE_LABELS: list[str] = list(ROUTE_LABELS.keys())

_CLASSIFIER_CACHE: dict[tuple[str, str], "OnnxZeroShotClassifier"] = {}
_CLASSIFIER_LOCK = threading.Lock()


def load_greetings(path: Path) -> set[str]:
    if not path.exists():
        logger.warning("Greetings file not found at %s; fast-path disabled.", path)
        return set()
    with open(path, encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


GREETINGS_SET: set[str] = load_greetings(_PROJECT_ROOT / "public" / "greetings.txt")


def _normalize_text(text: str) -> str:
    stripped = _PUNCT_STRIP_RE.sub("", text.strip().lower())
    return _WHITESPACE_RE.sub(" ", stripped)


def _find_entailment_id(label2id: dict[str, int] | None) -> int:
    if label2id:
        for label, idx in label2id.items():
            if "entail" in label.lower():
                return int(idx)
    return 2


class OnnxZeroShotClassifier:
    """Lightweight batched ONNX Runtime INT8 zero-shot NLI classifier (no PyTorch required)."""

    def __init__(self, model_name: str, onnx_file: str):
        model_path = hf_hub_download(repo_id=model_name, filename=onnx_file)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        config = AutoConfig.from_pretrained(model_name)
        self.entailment_id = _find_entailment_id(getattr(config, "label2id", None))

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        logger.info(
            "Loading ONNX router '%s' (%s) with providers=%s.",
            model_name,
            onnx_file,
            providers,
        )
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers,
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def __call__(
        self,
        query: str,
        candidate_labels: list[str],
        *,
        hypothesis_template: str = HYPOTHESIS_TEMPLATE,
    ) -> dict[str, Any]:
        hypotheses = [hypothesis_template.format(lbl) for lbl in candidate_labels]
        encoded = self.tokenizer(
            [query] * len(candidate_labels),
            hypotheses,
            padding=True,
            truncation=True,
            return_tensors="np",
        )
        feed = {
            name: np.asarray(encoded[name], dtype=np.int64)
            for name in self.input_names
            if name in encoded
        }
        logits = self.session.run(None, feed)[0]
        entail_logits = np.asarray(logits, dtype=np.float32)[:, self.entailment_id]

        # Numerically stable softmax across candidate labels (multi_label=False)
        shifted = entail_logits - np.max(entail_logits)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)

        order = np.argsort(probs)[::-1]
        return {
            "sequence": query,
            "labels": [candidate_labels[i] for i in order],
            "scores": [float(probs[i]) for i in order],
        }


def _get_classifier(model_name: str, onnx_file: str) -> OnnxZeroShotClassifier:
    """Lazily load and cache the ONNX INT8 zero-shot classifier per (model, file)."""
    key = (model_name, onnx_file)
    cached = _CLASSIFIER_CACHE.get(key)
    if cached is not None:
        return cached

    with _CLASSIFIER_LOCK:
        cached = _CLASSIFIER_CACHE.get(key)
        if cached is not None:
            return cached

        clf = OnnxZeroShotClassifier(model_name=model_name, onnx_file=onnx_file)
        _CLASSIFIER_CACHE[key] = clf
        return clf


class QueryRouter:
    def __init__(
        self,
        model_name: str = settings.ROUTER_MODEL_NAME,
        onnx_file: str = settings.ROUTER_ONNX_FILE,
        min_conf: float = settings.ROUTER_MIN_CONFIDENCE,
        classifier: Callable[..., dict[str, Any]] | None = None,
    ):
        self.model_name = model_name
        self.onnx_file = onnx_file
        self.min_conf = min_conf
        self._classifier = classifier

    async def warmup(self) -> None:
        """Pre-load the ONNX INT8 router model outside the event loop."""
        if self._classifier is None:
            await asyncio.to_thread(_get_classifier, self.model_name, self.onnx_file)

    async def query_router(self, query: str) -> RoutingDecision:
        """Route RAG flow according to the complexity of a user query."""
        cleaned_query = query.strip()
        if not cleaned_query or _normalize_text(cleaned_query) in GREETINGS_SET:
            return RoutingDecision(
                route=PipelineRoute.SNAPSHOT,
                confidence=1.0,
                reason="Greeting or empty query routed directly to snapshot.",
            )

        try:
            result = await asyncio.to_thread(self._classify, cleaned_query)
            top_label = result["labels"][0]
            top_score = float(result["scores"][0])
            route = ROUTE_LABELS[top_label]
        except Exception as exc:
            logger.error(
                "Query routing failed (%s: %s). Falling back safely to single_step.",
                type(exc).__name__,
                exc,
            )
            return RoutingDecision(
                route=PipelineRoute.SINGLE_STEP,
                confidence=0.0,
                reason="Router failed; defaulted safely to single_step.",
                fallback_used=True,
            )

        if route == PipelineRoute.SNAPSHOT and top_score < self.min_conf:
            logger.info(
                "Escalating low-confidence snapshot (%.2f < %.2f) to single_step.",
                top_score,
                self.min_conf,
            )
            return RoutingDecision(
                route=PipelineRoute.SINGLE_STEP,
                confidence=top_score,
                reason=(
                    f"Escalated from snapshot to single_step due to low confidence "
                    f"({top_score:.2f} < {self.min_conf:.2f}): {top_label}"
                ),
                fallback_used=True,
            )

        return RoutingDecision(
            route=route,
            confidence=top_score,
            reason=top_label,
            fallback_used=False,
        )

    def _classify(self, query: str) -> dict[str, Any]:
        clf = (
            self._classifier
            if self._classifier is not None
            else _get_classifier(self.model_name, self.onnx_file)
        )
        return clf(query, CANDIDATE_LABELS, hypothesis_template=HYPOTHESIS_TEMPLATE)
