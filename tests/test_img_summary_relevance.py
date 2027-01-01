# -*- coding: utf-8 -*-
"""relevance 二值门控单测: 全 mock 零网络.

内网开发机 embedding 不通 (MITM), 真链只验降级 (T4); 本文件覆盖全部分支逻辑.
"""
from __future__ import annotations

import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tasks.minutes.img_summary import relevance as rel


def _install_fake(monkeypatch, vec_fn=None, fail_batch=False, fail_all=False,
                  mismatch=False, raise_exc=None):
    """注入假 OpenAI client: 记录调用与输入, 按文本返回向量."""
    calls = {"n": 0, "inputs": []}

    def default_vec(t):
        if t.startswith("IMGVIEW"):
            return [1.0, 0.0]
        return [1.0, 0.0] if "related" in t else [0.0, 1.0]

    vec_fn = vec_fn or default_vec

    class _Emb:
        def create(self, input, model, encoding_format="float"):
            calls["n"] += 1
            calls["inputs"].append(list(input))
            if raise_exc is not None:
                raise raise_exc
            if fail_all:
                raise RuntimeError("boom")
            if fail_batch and len(input) > 1:
                raise RuntimeError("batch boom")
            data = [types.SimpleNamespace(embedding=vec_fn(t)) for t in input]
            if mismatch:
                data = data[:-1]
            return types.SimpleNamespace(data=data)

    fake = types.SimpleNamespace(embeddings=_Emb())
    monkeypatch.setattr(rel, "_client", lambda: fake)
    return calls


CTX_RELATED = ("para related one " + "r" * 80) + "\n\n" + ("para related two " + "r" * 80)
CTX_UNRELATED = ("para other one " + "o" * 80) + "\n\n" + ("para other two " + "o" * 80)


class TestJudgeBranches:
    def test_related(self, monkeypatch):
        calls = _install_fake(monkeypatch)
        r = rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", CTX_RELATED)
        assert r.branch == "related" and r.sim == pytest.approx(1.0)
        assert r.chunks == 2 and r.reason == "ok"
        assert calls["n"] == 1  # 3 条输入单批

    def test_unrelated(self, monkeypatch):
        _install_fake(monkeypatch)
        r = rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", CTX_UNRELATED)
        assert r.branch == "unrelated" and r.sim == pytest.approx(0.0)

    def test_empty_context_skips_embed(self, monkeypatch):
        calls = _install_fake(monkeypatch)
        r = rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", "   ")
        assert r.branch == "no_context" and r.reason == "empty_context"
        assert calls["n"] == 0

    def test_threshold_env_override(self, monkeypatch):
        _install_fake(monkeypatch, vec_fn=lambda t: [1.0, 0.0] if t.startswith("IMGVIEW") else [0.8, 0.6])
        monkeypatch.setenv("IMG_RELEVANCE_THRESHOLD", "0.9")
        assert rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", CTX_RELATED).branch == "unrelated"  # sim 0.8 < 0.9
        monkeypatch.setenv("IMG_RELEVANCE_THRESHOLD", "0.5")
        assert rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", CTX_RELATED).branch == "related"

    def test_threshold_invalid_fallback(self, monkeypatch):
        _install_fake(monkeypatch, vec_fn=lambda t: [1.0, 0.0] if t.startswith("IMGVIEW") else [0.8, 0.6])
        monkeypatch.setenv("IMG_RELEVANCE_THRESHOLD", "abc")
        assert rel.read_threshold() == rel.DEFAULT_THRESHOLD
        assert rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", CTX_RELATED).branch == "related"  # 0.8 >= 0.6
        monkeypatch.setenv("IMG_RELEVANCE_THRESHOLD", "1.5")
        assert rel.read_threshold() == rel.DEFAULT_THRESHOLD


class TestFailSafe:
    def test_all_fail_to_no_context(self, monkeypatch):
        _install_fake(monkeypatch, fail_all=True)
        r = rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", CTX_RELATED)
        assert r.branch == "no_context" and r.reason.startswith("gate_error:")

    def test_timeout_to_no_context(self, monkeypatch):
        _install_fake(monkeypatch, raise_exc=TimeoutError("gate timeout"))
        r = rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", CTX_RELATED)
        assert r.branch == "no_context" and r.reason.startswith("gate_error:")

    def test_vector_mismatch_to_no_context(self, monkeypatch):
        _install_fake(monkeypatch, mismatch=True)
        r = rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", CTX_RELATED)
        assert r.branch == "no_context" and r.reason.startswith("gate_error:")

    def test_batch_fail_fallback_per_item(self, monkeypatch):
        calls = _install_fake(monkeypatch, fail_batch=True)
        r = rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", CTX_RELATED)
        assert r.branch == "related"
        assert calls["n"] == 4  # 1 批失败 + 3 逐条


class TestChunking:
    def test_cap_even_sampling(self, monkeypatch):
        _install_fake(monkeypatch)
        ctx = "\n\n".join(f"para {i} " + "x" * 100 for i in range(100))
        r = rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", ctx)
        assert r.chunks == rel.CHUNK_CAP

    def test_small_fragment_merged(self):
        chunks = rel.chunk_context("a" * 200 + "\n\n" + "tiny")
        assert len(chunks) == 1 and "tiny" in chunks[0]

    def test_long_paragraph_split(self):
        chunks = rel.chunk_context("z" * 700)
        assert len(chunks) == 3 and all(len(c) <= rel.CHUNK_TARGET for c in chunks)

    def test_image_text_cap(self):
        assert len(rel.image_text("u" * 2000, "")) == rel.IMAGE_TEXT_CAP

    def test_image_text_uses_both_fields(self):
        assert rel.image_text("U", "O") == "U\nO"
        assert rel.image_text("", "O") == "O"


class TestEmbedMechanics:
    def test_batch_split_and_order(self, monkeypatch):
        calls = _install_fake(monkeypatch)
        monkeypatch.setattr(rel, "BATCH_SIZE", 2)
        ctx = "\n\n".join(f"para related {i} " + "r" * 80 for i in range(4))
        r = rel.judge("IMGVIEW 图片核心观点资源使用重要性结论", "", ctx)
        assert r.branch == "related" and calls["n"] == 3  # 5 输入 / 2 = 3 批
        flat = [t for batch in calls["inputs"] for t in batch]
        assert flat[0].startswith("IMGVIEW") and len(flat) == 5

    def test_newline_cleaned(self, monkeypatch):
        calls = _install_fake(monkeypatch)
        rel.judge("IMG\nVIEW 图片核心观点资源使用重要性结论", "", "para related one")
        assert all("\n" not in t for batch in calls["inputs"] for t in batch)

    def test_empty_texts(self, monkeypatch):
        _install_fake(monkeypatch)
        assert rel.embed_texts([]) == []


class TestThinImageBypass:
    """薄图旁路: mass<20 跳过 embedding 直接 related (context-primary)."""

    def test_zh_label_bypass_no_embed(self, monkeypatch):
        calls = _install_fake(monkeypatch)
        r = rel.judge("问答环节", "Q&A", CTX_RELATED)
        assert r.branch == "related" and r.reason == "thin_image_context_primary"
        assert calls["n"] == 0

    def test_en_label_bypass(self, monkeypatch):
        calls = _install_fake(monkeypatch)
        r = rel.judge("议程", "Agenda", CTX_RELATED)
        assert r.branch == "related" and r.reason == "thin_image_context_primary"
        assert calls["n"] == 0

    def test_mixed_label_bypass(self, monkeypatch):
        _install_fake(monkeypatch)
        r = rel.judge("议程", "Agenda items", CTX_RELATED)
        assert r.reason == "thin_image_context_primary"  # 2 + 2*6 = 14 < 20

    def test_en_substantive_uses_gate(self, monkeypatch):
        calls = _install_fake(monkeypatch)
        r = rel.judge("性能压测结论", "TPS 2600 vs target 3000 gap 100 plan next week", CTX_RELATED)
        assert r.reason == "ok" and calls["n"] == 1  # 6 + 10*6 = 66 >= 20

    def test_sparse_chart_uses_gate(self, monkeypatch):
        calls = _install_fake(monkeypatch)
        r = rel.judge("压测未达标需扩容", "2600 3000", CTX_RELATED)
        assert r.reason == "ok" and calls["n"] == 1  # 8 + 1*6 + 2*6 = 26 >= 20

    def test_mass_boundary_20_uses_gate(self, monkeypatch):
        calls = _install_fake(monkeypatch)
        und = "一二三四五六七八九十甲乙丙丁"  # 14 CJK
        r = rel.judge(und, "X", CTX_RELATED)  # 14 + 6 = 20, 严格 < 才旁路
        assert r.reason == "ok" and calls["n"] == 1

    def test_thin_empty_context_no_context(self, monkeypatch):
        calls = _install_fake(monkeypatch)
        r = rel.judge("问答环节", "Q&A", "  ")
        assert r.branch == "no_context" and r.reason == "empty_context"
        assert calls["n"] == 0

    def test_info_mass_formula(self):
        assert rel.info_mass("Q&A") == 6
        assert rel.info_mass("问答环节") == 4
        assert rel.info_mass("问答环节\nQ&A") == 10
        assert rel.info_mass("") == 0
        assert rel.info_mass("———") == 0  # 纯标点不计词


class TestCosine:
    def test_orthogonal_and_same(self):
        assert rel.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
        assert rel.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)

    def test_zero_vector_safe(self):
        assert rel.cosine_similarity([0, 0], [1, 0]) == pytest.approx(0.0)