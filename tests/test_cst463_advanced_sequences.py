"""Numerical and rendering checks for the lecture 18–22 exercises."""

import numpy as np
import pytest

from QuizGenerator.generation.contentast import Equation, MathExpression, Matrix
from QuizGenerator.generation.premade_questions.cst463.models.advanced_sequence_questions import (
  AttentionForwardPass,
  LanguageModelPerplexity,
  QLearningWalkthrough,
  SelfAttentionForwardPass,
  TransformerFinishBlock,
)


def test_attention_known_weighted_average():
  output, weights = AttentionForwardPass.simple_attention(
    np.array([[1.0]]), np.array([[0.0], [np.log(3)]]), np.array([[2.0], [6.0]])
  )
  np.testing.assert_allclose(weights, [[0.25, 0.75]])
  np.testing.assert_allclose(output, [[5]])


@pytest.mark.parametrize("seed", range(10))
def test_masked_attention_cannot_read_future(seed):
  ctx = SelfAttentionForwardPass._build_context(rng_seed=seed, causal_mask=True, target_position="all")
  np.testing.assert_array_equal(ctx.weights[np.triu_indices(3, 1)], 0)
  np.testing.assert_allclose(ctx.weights.sum(axis=1), 1)
  np.testing.assert_allclose(ctx.output[0], ctx.V[0])


def test_perplexity_is_geometric_mean_of_inverse_probabilities():
  ctx = LanguageModelPerplexity._build_context(rng_seed=9)
  expected = np.prod(1 / ctx.selected) ** (1 / len(ctx.selected))
  assert ctx.perplexity == pytest.approx(expected)


def test_q_updates_use_current_table_and_terminal_has_no_bootstrap():
  ctx = QLearningWalkthrough._build_context(rng_seed=4, num_steps=6)
  table = {s: list(v) for s, v in ctx.initial.items()}
  for t in ctx.traces:
    future = max(table[t["next_state"]]) if t["next_state"] else 0
    target = t["reward"] + ctx.discount * future
    old = table[t["state"]][t["action"]]
    new = (1 - ctx.eta) * old + ctx.eta * target
    assert t["target"] == pytest.approx(target)
    assert t["updated"] == pytest.approx(new)
    table[t["state"]][t["action"]] = new
  assert ctx.traces[-1]["target"] == ctx.traces[-1]["reward"]


@pytest.mark.parametrize("steps", [1, 3, 6])
def test_q_feedback_retains_all_steps_within_canvas_size_budget(steps):
  # Upload probes succeeded below 4 KB and failed around 7 KB. Keep margin
  # below the suspected cutoff without truncating any calculation stages.
  for seed in range(20):
    instance = QLearningWalkthrough("Q-learning", 1, num_steps=steps).instantiate(rng_seed=seed)
    html = instance.explanation.render("html")
    assert len(html.encode("utf-8")) < 3800
    for label in ("1. Old Q", "2. ", "3. Target", "4. Surprise", "5. Adjustment", "6. New Q"):
      assert html.count(label) == steps
    assert html.count("Updated table:") == steps
    assert "Terminal: future value = 0" in html


def test_transformer_uses_population_variance_and_post_norm():
  ctx = TransformerFinishBlock._build_context(rng_seed=8)
  r = ctx.x + ctx.a
  u = (r - r.mean()) / np.sqrt(np.mean((r - r.mean()) ** 2) + ctx.epsilon)
  second = u + ctx.W2 @ np.maximum(ctx.W1 @ u + ctx.b1, 0) + ctx.b2
  expected = (second - second.mean()) / np.sqrt(np.mean((second - second.mean()) ** 2) + ctx.epsilon)
  np.testing.assert_allclose(ctx.z, expected)


def test_typst_greek_subscripts_and_roman_function_names():
  assert Equation(r"\alpha_{2}").render("typst") == "$ alpha_(2) $"
  assert "\\" not in Equation(r"\mathrm{ReLU}(x)").render("typst")


def test_composed_equation_has_no_nested_html_math_delimiters():
  expression = MathExpression([
    Equation(r"\mathrm{FFN}(u) =", inline=True), Matrix([[1], [2]]),
  ])
  html = expression.render("html")
  assert r"\(" not in html
  assert r"\)" not in html
  assert r"\mathrm{FFN}(u) =" in html


def test_typst_fraction_handles_nested_braces_and_parenthesized_terms():
  source = r"\frac{(1)(2) + (3)(4)}{\sqrt{2}}"
  rendered = Equation(source).render("typst")
  assert "frac((1)(2) + (3)(4)," in rendered
  assert r"\frac" not in rendered
  assert r"\sqrt" not in rendered
