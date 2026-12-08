from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import rag.router.query_router as router_mod
from rag.router.query_router import (
    CANDIDATE_LABELS,
    GREETINGS_SET,
    HYPOTHESIS_TEMPLATE,
    ROUTE_LABELS,
    OnnxZeroShotClassifier,
    QueryRouter,
    _get_classifier,
    load_greetings,
)
from rag.router.schema import PipelineRoute, RoutingDecision


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def label_for(route: PipelineRoute) -> str:
    for label, mapped in ROUTE_LABELS.items():
        if mapped is route:
            return label
    raise KeyError(route)


def make_nli_result(top_route: PipelineRoute, top_score: float) -> dict:
    top_label = label_for(top_route)
    others = [lbl for lbl in CANDIDATE_LABELS if lbl != top_label]
    rem = max(0.0, 1.0 - top_score) / len(others)
    return {
        "sequence": "query",
        "labels": [top_label, *others],
        "scores": [top_score, *[rem for _ in others]],
    }


@pytest.fixture
def mock_classifier() -> MagicMock:
    return MagicMock()


@pytest.fixture
def router(mock_classifier: MagicMock) -> QueryRouter:
    return QueryRouter(classifier=mock_classifier, min_conf=0.30)


# ---------------------------------------------------------------------------
# Schema & Greetings
# ---------------------------------------------------------------------------


class TestRoutingDecisionSchema:
    @pytest.mark.parametrize(
        ("raw_route", "expected"),
        [
            ("snapshot", PipelineRoute.SNAPSHOT),
            ("SNAPSHOT", PipelineRoute.SNAPSHOT),
            ("single-step", PipelineRoute.SINGLE_STEP),
            ("  MULTI STEP ", PipelineRoute.MULTI_STEP),
            ("Agentic", PipelineRoute.AGENTIC),
        ],
    )
    def test_normalizes_route_casing_and_separators(
        self, raw_route: str, expected: PipelineRoute
    ) -> None:
        assert RoutingDecision(route=raw_route).route is expected

    @pytest.mark.parametrize(("raw", "expected"), [(-0.2, 0.0), (0.41, 0.41), (1.5, 1.0)])
    def test_clamps_confidence(self, raw: float, expected: float) -> None:
        assert RoutingDecision(confidence=raw).confidence == pytest.approx(expected)

    def test_loads_public_greetings_and_handles_missing_file(self, tmp_path) -> None:
        assert len(GREETINGS_SET) > 100
        assert "hello" in GREETINGS_SET
        assert "kumusta" in GREETINGS_SET
        assert load_greetings(tmp_path / "missing.txt") == set()


# ---------------------------------------------------------------------------
# ONNX Classifier Math, Singleton Cache & Fast-Paths
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestOnnxClassifierAndFastPaths:
    @pytest.mark.parametrize(
        "greeting",
        ["hi", "Hello!", "  GOOD   morning!! ", "kumusta?", "konnichiwa!", ""],
    )
    async def test_greetings_and_blank_route_to_snapshot_without_model_call(
        self,
        router: QueryRouter,
        mock_classifier: MagicMock,
        greeting: str,
    ) -> None:
        decision = await router.query_router(greeting)

        assert decision.route is PipelineRoute.SNAPSHOT
        assert decision.confidence == pytest.approx(1.0)
        assert decision.fallback_used is False
        mock_classifier.assert_not_called()

    def test_get_classifier_caches_singleton_per_model_and_file(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_cls = MagicMock(side_effect=lambda **kwargs: MagicMock())
        monkeypatch.setattr(router_mod, "OnnxZeroShotClassifier", fake_cls)
        monkeypatch.setattr(router_mod, "_CLASSIFIER_CACHE", {})

        first = _get_classifier("Xenova/bart-large-mnli", "onnx/model_int8.onnx")
        second = _get_classifier("Xenova/bart-large-mnli", "onnx/model_int8.onnx")

        assert first is second
        fake_cls.assert_called_once_with(
            model_name="Xenova/bart-large-mnli",
            onnx_file="onnx/model_int8.onnx",
        )

    def test_onnx_classifier_batches_hypotheses_and_applies_entailment_softmax(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_tokenizer = MagicMock(
            return_value={
                "input_ids": np.ones((4, 8), dtype=np.int64),
                "attention_mask": np.ones((4, 8), dtype=np.int64),
            }
        )
        fake_session = MagicMock()
        fake_session.get_inputs.return_value = [
            SimpleNamespace(name="input_ids"),
            SimpleNamespace(name="attention_mask"),
        ]
        # Logits shape (4, 3): col 2 is entailment -> index 2 (multi_step) highest
        fake_session.run.return_value = [
            np.array(
                [
                    [1.0, 0.0, 0.2],
                    [0.5, 0.0, 1.1],
                    [-1.0, 0.0, 3.0],
                    [0.2, 0.0, 0.8],
                ],
                dtype=np.float32,
            )
        ]

        monkeypatch.setattr(router_mod, "hf_hub_download", MagicMock(return_value="fake.onnx"))
        monkeypatch.setattr(
            router_mod.AutoTokenizer, "from_pretrained", MagicMock(return_value=fake_tokenizer)
        )
        monkeypatch.setattr(
            router_mod.AutoConfig,
            "from_pretrained",
            MagicMock(
                return_value=SimpleNamespace(
                    label2id={"contradiction": 0, "neutral": 1, "entailment": 2}
                )
            ),
        )
        monkeypatch.setattr(
            router_mod.ort, "InferenceSession", MagicMock(return_value=fake_session)
        )

        clf = OnnxZeroShotClassifier("Xenova/bart-large-mnli", "onnx/model_int8.onnx")
        out = clf("Compare 2022 vs 2024 policy", CANDIDATE_LABELS)

        assert out["labels"][0] == CANDIDATE_LABELS[2]
        assert sum(out["scores"]) == pytest.approx(1.0, abs=1e-5)
        assert out["scores"][0] > 0.7
        # Single batched ONNX call for all 4 candidate labels
        fake_session.run.assert_called_once()


# ---------------------------------------------------------------------------
# 4-Tier Zero-Shot Classification
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestQueryRouterClassification:
    @pytest.mark.parametrize(
        ("query", "expected_route", "score"),
        [
            ("What is 25 * 4?", PipelineRoute.SNAPSHOT, 0.62),
            ("What's the company policy for remote work?", PipelineRoute.SINGLE_STEP, 0.58),
            (
                "Compare the remote work policy from 2022 with the new 2024 revision",
                PipelineRoute.MULTI_STEP,
                0.71,
            ),
            (
                "Search the latest policy for travel, write documentation and email it to me",
                PipelineRoute.AGENTIC,
                0.66,
            ),
        ],
    )
    async def test_routes_all_four_pipeline_tiers(
        self,
        router: QueryRouter,
        mock_classifier: MagicMock,
        query: str,
        expected_route: PipelineRoute,
        score: float,
    ) -> None:
        mock_classifier.return_value = make_nli_result(expected_route, score)

        decision = await router.query_router(query)

        assert decision.route is expected_route
        assert decision.confidence == pytest.approx(score)
        assert decision.reason == label_for(expected_route)
        assert decision.fallback_used is False
        mock_classifier.assert_called_once_with(
            query, CANDIDATE_LABELS, hypothesis_template=HYPOTHESIS_TEMPLATE
        )


# ---------------------------------------------------------------------------
# Confidence Gate & Safe Fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestQueryRouterSafetyAndFallbacks:
    async def test_low_confidence_snapshot_escalates_to_single_step(
        self,
        router: QueryRouter,
        mock_classifier: MagicMock,
    ) -> None:
        mock_classifier.return_value = make_nli_result(PipelineRoute.SNAPSHOT, 0.26)

        decision = await router.query_router("What is project Apollo?")

        assert decision.route is PipelineRoute.SINGLE_STEP
        assert decision.confidence == pytest.approx(0.26)
        assert decision.fallback_used is True
        assert "Escalated from snapshot to single_step" in (decision.reason or "")

    async def test_exact_boundary_snapshot_and_non_snapshot_not_overridden(
        self,
        router: QueryRouter,
        mock_classifier: MagicMock,
    ) -> None:
        mock_classifier.return_value = make_nli_result(PipelineRoute.SNAPSHOT, 0.30)
        boundary = await router.query_router("What is 2 + 2?")
        assert boundary.route is PipelineRoute.SNAPSHOT
        assert boundary.fallback_used is False

        mock_classifier.return_value = make_nli_result(PipelineRoute.MULTI_STEP, 0.28)
        multi = await router.query_router("Compare 2022 and 2024 policies")
        assert multi.route is PipelineRoute.MULTI_STEP
        assert multi.fallback_used is False

    @pytest.mark.parametrize(
        "bad_behavior",
        [
            RuntimeError("ONNX runtime failure"),
            {"labels": [], "scores": []},
            {"labels": ["unknown label"], "scores": [0.99]},
        ],
    )
    async def test_classifier_errors_or_bad_output_fall_back_safely(
        self,
        router: QueryRouter,
        mock_classifier: MagicMock,
        bad_behavior: object,
    ) -> None:
        if isinstance(bad_behavior, Exception):
            mock_classifier.side_effect = bad_behavior
        else:
            mock_classifier.return_value = bad_behavior

        decision = await router.query_router("Explain our deployment SLA")

        assert decision.route is PipelineRoute.SINGLE_STEP
        assert decision.confidence == pytest.approx(0.0)
        assert decision.fallback_used is True
