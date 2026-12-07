"""Hand-calculable exercises for CST463 lectures 18–22."""

import numpy as np

import QuizGenerator.generation.contentast as ca
from QuizGenerator.generation.question import Question, QuestionRegistry

from .attention import AttentionForwardPass as LegacyAttention


def fmt(v):
  return f"{float(v):.4f}".rstrip("0").rstrip(".")


def mat(data):
  data = np.atleast_2d(data)
  return ca.MathExpression([ca.Matrix([[fmt(v) for v in row] for row in data],
                                    bracket_type="b")], inline=True)


def rand(ctx, rows, cols):
  return np.array([[ctx.rng.randint(-1, 1) for _ in range(cols)] for _ in range(rows)])


def softmax(scores):
  e = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
  return e / e.sum(axis=-1, keepdims=True)


def answer_table(body, groups):
  answers, rows = [], []
  for label, values in groups:
    values = np.atleast_1d(values)
    row = [ca.Equation(label, inline=True)]
    for value in values:
      answer = ca.AnswerTypes.Float(float(value), label="")
      answers.append(answer)
      row.append(answer)
    rows.append(row)
  width = max(len(row) for row in rows)
  body.add_element(ca.Table(data=[row + [""] * (width - len(row)) for row in rows]))
  return answers


class NumericalExercise(Question):
  def __init__(self, *args, **kwargs):
    kwargs.setdefault("topic", Question.Topic.ML_OPTIMIZATION)
    super().__init__(*args, **kwargs)

  @staticmethod
  def precision(body):
    body.add_element(ca.OnlyHtml([ca.Paragraph([
      "Keep full precision in intermediate calculations. Round submitted answers "
      "to four decimal places. Vector entries are listed from left to right.",
    ])]))


def attention_solution(section, q, keys, values, weights, output, allowed):
  scores = keys @ q / np.sqrt(len(q))
  section.add_element(ca.Paragraph([
    "Compare the query with each key using a scaled dot product. Only allowed "
    "positions participate in softmax; masked positions have weight zero.",
  ]))
  for j in allowed:
    terms = " + ".join(f"({fmt(a)})({fmt(b)})" for a, b in zip(q, keys[j]))
    section.add_element(ca.Equation(
      f"s_{{{j + 1}}} = ({terms}) / \\sqrt{{{len(q)}}} = {fmt(scores[j])}"
    ))
  denom = " + ".join(f"e^{{{fmt(scores[j])}}}" for j in allowed)
  for j in range(len(keys)):
    if j in allowed:
      section.add_element(ca.Equation(
        f"\\alpha_{{{j + 1}}} = e^{{{fmt(scores[j])}}} / ({denom}) = {fmt(weights[j])}"
      ))
    else:
      section.add_element(ca.Paragraph([f"Position {j + 1} is masked: its weight is 0."]))
  section.add_element(ca.Paragraph([
    "The weights sum to one. Blend the values using those weights, component by component:",
  ]))
  for k in range(values.shape[1]):
    terms = " + ".join(f"({fmt(weights[j])})({fmt(values[j, k])})" for j in allowed)
    section.add_element(ca.Equation(f"c_{{{k + 1}}} = {terms} = {fmt(output[k])}"))
  section.add_element(ca.Paragraph([
    "Intermediate decimals shown here are abbreviated; results use full precision.",
  ]))


@QuestionRegistry.register("cst463.attention.forward-pass")
class AttentionForwardPass(NumericalExercise):
  """A single query reading several source positions."""

  simple_attention = staticmethod(LegacyAttention.simple_attention)

  @classmethod
  def _build_context(cls, *, rng_seed=None, **kwargs):
    ctx = super()._build_context(rng_seed=rng_seed, **kwargs)
    n, d, dv = kwargs.get("seq_len", 3), kwargs.get("key_dimension", 2), kwargs.get("value_dimension", 2)
    if not (2 <= n <= 5 and 1 <= d <= 4 and 1 <= dv <= 4):
      raise ValueError("Use 2–5 positions and dimensions of 1–4")
    ctx["q"], ctx["K"] = rand(ctx, 1, d)[0], rand(ctx, n, d)
    ctx["V"] = ctx.K.copy() if kwargs.get("shared_keys_values", False) else rand(ctx, n, dv)
    ctx["scores"] = ctx.K @ ctx.q / np.sqrt(d)
    ctx["weights"] = softmax(ctx.scores)
    ctx["output"] = ctx.weights @ ctx.V
    return ctx

  @classmethod
  def is_interesting_ctx(cls, ctx):
    return np.ptp(ctx.weights) > 0.1 and max(ctx.weights) < 0.95 and np.ptp(ctx.V, axis=0).max() > 0

  @classmethod
  def _build_body(cls, ctx):
    body = ca.Section([ca.Paragraph([
      "Compute the scaled dot-product scores s, attention weights α, and context "
      "vector c. Rows of K and V correspond to source positions. Enter each vector's components from left to right.",
    ])])
    body.add_element(ca.Table(headers=["Query q", "Keys K", "Values V"],
                              data=[[mat(ctx.q), mat(ctx.K), mat(ctx.V)]]))
    cls.precision(body)
    return body, answer_table(body, [("s", ctx.scores), (r"\alpha", ctx.weights), ("c", ctx.output)])

  @classmethod
  def _build_explanation(cls, ctx):
    section = ca.Section()
    attention_solution(section, ctx.q, ctx.K, ctx.V, ctx.weights, ctx.output, list(range(len(ctx.K))))
    return section, []


@QuestionRegistry.register("cst463.transformer.finish-block")
class TransformerFinishBlock(NumericalExercise):
  """Finish a post-norm block after attention has already been computed."""

  @classmethod
  def _build_context(cls, *, rng_seed=None, **kwargs):
    ctx = super()._build_context(rng_seed=rng_seed, **kwargs)
    d, hidden = kwargs.get("dimension", 3), kwargs.get("hidden_dimension", 4)
    if not (3 <= d <= 4 and 2 <= hidden <= 6):
      raise ValueError("Use dimension 3–4 and hidden_dimension 2–6")
    ctx["full_block"] = kwargs.get("full_block", True)
    ctx["epsilon"] = 0.00001
    ctx["x"], ctx["a"] = rand(ctx, 1, d)[0], rand(ctx, 1, d)[0]
    ctx["residual"] = ctx.x + ctx.a
    def norm(v):
      return (v - v.mean()) / np.sqrt(v.var() + ctx.epsilon)
    ctx["u"] = norm(ctx.residual)
    ctx["W1"], ctx["W2"] = rand(ctx, hidden, d), rand(ctx, d, hidden)
    ctx["b1"], ctx["b2"] = rand(ctx, 1, hidden)[0], rand(ctx, 1, d)[0]
    ctx["pre"] = ctx.W1 @ ctx.u + ctx.b1
    ctx["relu"] = np.maximum(ctx.pre, 0)
    ctx["ffn"] = ctx.W2 @ ctx.relu + ctx.b2
    ctx["second"] = ctx.u + ctx.ffn
    ctx["z"] = norm(ctx.second)
    return ctx

  @classmethod
  def is_interesting_ctx(cls, ctx):
    return (np.ptp(ctx.residual) > 0 and
            (not ctx.full_block or (np.any(ctx.pre < 0) and np.any(ctx.pre > 0)
                                    and np.ptp(ctx.second) > 0 and np.any(ctx.ffn != 0))))

  @classmethod
  def _build_body(cls, ctx):
    body = ca.Section([ca.Paragraph([
      "Attention has already produced vector a for one token. Finish this "
      "post-normalization transformer block. Use population variance (divide by "
      "the vector dimension), ε = 0.00001, and elementwise normalization scale "
      "γ = 1 and shift β = 0. Vectors shown in the table are column vectors.",
    ])])
    body.add_element(ca.Equation(r"u = \mathrm{LayerNorm}(x+a)"))
    names = [("x", ctx.x), ("a", ctx.a)]
    groups = [("x+a", ctx.residual), ("u", ctx.u)]
    if ctx.full_block:
      body.add_element(ca.Equation(r"z = \mathrm{LayerNorm}(u + W_2\mathrm{ReLU}(W_1u+b_1)+b_2)"))
      names += [("W_1", ctx.W1), ("b_1", ctx.b1), ("W_2", ctx.W2), ("b_2", ctx.b2)]
      groups += [("W_1u+b_1", ctx.pre), (r"\mathrm{ReLU}(W_1u+b_1)", ctx.relu),
                 (r"\mathrm{FFN}(u)", ctx.ffn), (r"u+\mathrm{FFN}(u)", ctx.second), ("z", ctx.z)]
    body.add_element(ca.Table(headers=["Quantity", "Value"], data=[
      [ca.Equation(n, inline=True), mat(v.reshape(-1, 1) if v.ndim == 1 else v)] for n, v in names
    ]))
    body.add_element(ca.Paragraph(["Fill each row with the components of the indicated vector, in order."]))
    cls.precision(body)
    return body, answer_table(body, groups)

  @classmethod
  def _build_explanation(cls, ctx):
    section = ca.Section([ca.Paragraph([
      "First add the original token vector back to its attention output. This "
      "residual preserves the token's original information.",
    ])])
    section.add_element(ca.MathExpression(["x+a = ", ca.Matrix(ctx.x + ctx.a, bracket_type="b")]))
    stages = [("u", ctx.residual, ctx.u)]
    if ctx.full_block:
      stages.append(("z", ctx.second, ctx.z))
    for index, (label, source, output) in enumerate(stages):
      if index:
        section.add_element(ca.Paragraph([
          "Refine this token independently with the shared feed-forward network. "
          "ReLU replaces negative components by zero; the second linear layer "
          "has no activation. Add its result back to u before normalizing again.",
        ]))
        section.add_element(ca.MathExpression([
          "W_1u+b_1 = ", ca.Matrix(ctx.W1, bracket_type="b"),
          r" \cdot ", ca.Matrix(np.round(ctx.u, 4), bracket_type="b"),
          " + ", ca.Matrix(ctx.b1, bracket_type="b"),
          " = ", ca.Matrix(np.round(ctx.pre, 4), bracket_type="b"),
        ]))
        section.add_element(ca.MathExpression([
          ca.Equation(r"\mathrm{FFN}(u) =", inline=True), ca.Matrix(ctx.W2, bracket_type="b"),
          r" \cdot ", ca.Matrix(np.round(ctx.relu, 4), bracket_type="b"),
          " + ", ca.Matrix(ctx.b2, bracket_type="b"),
          " = ", ca.Matrix(np.round(ctx.ffn, 4), bracket_type="b"),
        ]))
        for symbol, value in [("W_1u+b_1", ctx.pre), (r"\mathrm{ReLU}(W_1u+b_1)", ctx.relu),
                              (r"\mathrm{FFN}(u)", ctx.ffn), (r"u+\mathrm{FFN}(u)", ctx.second)]:
          section.add_element(ca.MathExpression([
            ca.Equation(symbol + " =", inline=True), ca.Matrix(np.round(value, 4), bracket_type="b"),
          ]))
      terms = " + ".join(f"({fmt(v)})" for v in source)
      section.add_element(ca.Equation(f"\\mu = ({terms}) / {len(source)} = {fmt(source.mean())}"))
      squares = " + ".join(f"({fmt(v)}-({fmt(source.mean())}))^2" for v in source)
      section.add_element(ca.Equation(f"\\sigma^2 = ({squares}) / {len(source)} = {fmt(source.var())}"))
      section.add_element(ca.Paragraph([
        "Subtract this mean from each component and divide by the square root "
        "of variance plus ε. The scale and shift are 1 and 0:",
      ]))
      for k, value in enumerate(source, 1):
        section.add_element(ca.Equation(
          f"{label}_{{{k}}} = ({fmt(value)} - ({fmt(source.mean())})) / "
          f"\\sqrt{{{fmt(source.var())} + 0.00001}} = {fmt(output[k - 1])}"
        ))
      section.add_element(ca.MathExpression([label + " = ", ca.Matrix(np.round(output, 4), bracket_type="b")]))
    section.add_element(ca.Paragraph(["Shown decimals are abbreviated; intermediate computations retain full precision."]))
    return section, []


@QuestionRegistry.register("cst463.language-model.perplexity")
class LanguageModelPerplexity(NumericalExercise):
  """Select actual next-token probabilities, compute mean loss and perplexity."""

  @classmethod
  def _build_context(cls, *, rng_seed=None, **kwargs):
    ctx = super()._build_context(rng_seed=rng_seed, **kwargs)
    n, vocab = kwargs.get("sequence_length", 4), kwargs.get("vocabulary_size", 3)
    if not (2 <= n <= 6 and 2 <= vocab <= 5):
      raise ValueError("Use 2–6 predictions and vocabulary_size 2–5")
    rows = []
    for _ in range(n):
      cuts = sorted(ctx.rng.sample(range(1, 20), vocab - 1))
      rows.append(np.diff([0, *cuts, 20]) / 20)
    ctx["probabilities"] = np.array(rows)
    ctx["targets"] = [ctx.rng.randrange(vocab) for _ in range(n)]
    ctx["selected"] = np.array([row[t] for row, t in zip(rows, ctx.targets)])
    ctx["losses"] = -np.log(ctx.selected)
    ctx["loss"] = float(ctx.losses.mean())
    ctx["perplexity"] = float(np.exp(ctx.loss))
    return ctx

  @classmethod
  def is_interesting_ctx(cls, ctx):
    return len(set(ctx.selected)) > 1 and any(t != row.argmax() for row, t in zip(ctx.probabilities, ctx.targets))

  @classmethod
  def _build_body(cls, ctx):
    body = ca.Section([ca.Paragraph([
      "The table gives next-token probabilities on held-out text. The final "
      "column is the token that actually followed each prefix. Calculate the "
      "loss at each position, the mean cross-entropy loss L, and perplexity. "
      "Use natural logarithms and give each position equal weight.",
    ])])
    tokens = list("ABCDE"[:ctx.probabilities.shape[1]])
    body.add_element(ca.Table(headers=["Position", *tokens, "Actual next token"], data=[
      [i + 1, *[fmt(v) for v in row], tokens[t]] for i, (row, t) in enumerate(zip(ctx.probabilities, ctx.targets))
    ]))
    cls.precision(body)
    return body, answer_table(body, [(f"\\ell_{{{i + 1}}}", v) for i, v in enumerate(ctx.losses)] +
                              [("L", ctx.loss), (r"\mathrm{PPL}", ctx.perplexity)])

  @classmethod
  def _build_explanation(cls, ctx):
    section = ca.Section([ca.Paragraph([
      "At each position, use the probability assigned to the actual next token, "
      "even when another token was more probable. Its loss is the negative natural logarithm.",
    ])])
    for i, (p, loss) in enumerate(zip(ctx.selected, ctx.losses), 1):
      section.add_element(ca.Equation(f"\\ell_{{{i}}} = -\\ln({fmt(p)}) = {fmt(loss)}"))
    terms = " + ".join(fmt(v) for v in ctx.losses)
    section.add_element(ca.Equation(f"L = \\frac{{{terms}}}{{{len(ctx.losses)}}} = {fmt(ctx.loss)}"))
    section.add_element(ca.Equation(f"\\mathrm{{PPL}} = e^L = e^{{{fmt(ctx.loss)}}} = {fmt(ctx.perplexity)}"))
    section.add_element(ca.Paragraph([
      "Exponentiating the average loss converts it to an effective number of "
      "equally likely choices. This is the geometric mean of the inverse "
      "actual-token probabilities. Intermediate values above are abbreviated.",
    ]))
    return section, []


@QuestionRegistry.register("cst463.rl.q-learning")
class QLearningWalkthrough(NumericalExercise):
  """A few immediate, in-order updates of a two-action Q-table."""

  @classmethod
  def _build_context(cls, *, rng_seed=None, **kwargs):
    ctx = super()._build_context(rng_seed=rng_seed, **kwargs)
    steps = kwargs.get("num_steps", 3)
    if not 1 <= steps <= 6:
      raise ValueError("num_steps must be between 1 and 6")
    ctx["eta"], ctx["discount"] = ctx.rng.choice((0.25, 0.5)), ctx.rng.choice((0.5, 0.9))
    initial = {s: [float(ctx.rng.randint(-2, 4)) for _ in range(2)] for s in "ABC"}
    current = {s: list(v) for s, v in initial.items()}
    traces = []
    state = "A"
    for i in range(steps):
      action = ctx.rng.randrange(2)
      terminal = i == steps - 1
      next_state = None if terminal else "ABC"[(i + 1) % 3]
      reward = ctx.rng.choice((4, 6, 8)) if terminal else ctx.rng.choice((-2, -1, 1))
      old = current[state][action]
      next_values = [] if terminal else list(current[next_state])
      best = 0 if terminal else max(next_values)
      target = reward + ctx.discount * best
      updated = old + ctx.eta * (target - old)
      traces.append(dict(state=state, action=action, reward=reward, next_state=next_state,
                         old=old, next_values=next_values, best=best, target=target, updated=updated))
      current[state][action] = updated
      state = next_state
    ctx["initial"], ctx["traces"] = initial, traces
    return ctx

  @classmethod
  def is_interesting_ctx(cls, ctx):
    return all(abs(t["updated"] - t["old"]) >= 0.1 for t in ctx.traces)

  @classmethod
  def _build_body(cls, ctx):
    body = ca.Section([ca.Paragraph([
      "Update the Q-table using the observed transitions below, in order. "
      "Apply each update immediately and change only the entry for the action "
      "taken. For each transition, give its target and the new Q-value. "
      "A terminal transition has no future-value contribution.",
    ])])
    body.add_element(ca.Paragraph([
      f"Learning rate η = {fmt(ctx.eta)}; discount γ = {fmt(ctx.discount)}.",
    ]))
    body.add_element(ca.Table(headers=["State", "Q(left)", "Q(right)"],
                              data=[[s, *[fmt(v) for v in row]] for s, row in ctx.initial.items()]))
    body.add_element(ca.Table(headers=["Step", "State", "Action", "Reward", "Next state"], data=[
      [i, t["state"], ("left", "right")[t["action"]], t["reward"], t["next_state"] or "terminal"]
      for i, t in enumerate(ctx.traces, 1)
    ]))
    cls.precision(body)
    answers, rows = [], []
    for i, trace in enumerate(ctx.traces, 1):
      pair = [ca.AnswerTypes.Float(trace[k], label="") for k in ("target", "updated")]
      answers.extend(pair)
      rows.append([i, *pair])
    body.add_element(ca.Table(headers=["Step", "Target", "Updated Q-value"], data=rows))
    return body, answers

  @classmethod
  def _build_explanation(cls, ctx):
    section = ca.Section([ca.Equation(
      r"Q(s,a) \leftarrow Q(s,a) + \eta\left(r + \gamma\max_{a'}Q(s',a')-Q(s,a)\right)"
    )])
    for i, t in enumerate(ctx.traces, 1):
      section.add_element(ca.Paragraph([
        f"Step {i}: update ({t['state']}, {('left', 'right')[t['action']]}). "
        + ("The episode ends, so the future-value contribution is zero."
           if t["next_state"] is None else
           f"The next state's current action values are {', '.join(fmt(v) for v in t['next_values'])}; "
           f"use their maximum, {fmt(t['best'])}, regardless of which action was observed next."),
      ]))
      section.add_element(ca.Equation(
        f"\\mathrm{{target}} = {t['reward']} + ({fmt(ctx.discount)})({fmt(t['best'])}) = {fmt(t['target'])}"
      ))
      section.add_element(ca.Equation(
        f"Q_{{new}} = {fmt(t['old'])} + ({fmt(ctx.eta)})"
        f"({fmt(t['target'])} - ({fmt(t['old'])})) = {fmt(t['updated'])}"
      ))
      section.add_element(ca.Paragraph([
        "The difference between target and old estimate is the prediction error. "
        "The learning rate moves the estimate partway toward the target; all other entries stay fixed.",
      ]))
    return section, []


@QuestionRegistry.register("cst463.attention.self-attention")
class SelfAttentionForwardPass(NumericalExercise):
  """Embedding projections followed by attention at selected positions."""

  @classmethod
  def _build_context(cls, *, rng_seed=None, **kwargs):
    ctx = super()._build_context(rng_seed=rng_seed, **kwargs)
    n, d = kwargs.get("seq_len", 3), kwargs.get("dimension", 2)
    pos = kwargs.get("target_position", 2)
    if not (2 <= n <= 4 and 1 <= d <= 3):
      raise ValueError("Use 2–4 positions and dimensions of 1–3")
    if pos != "all" and (not isinstance(pos, int) or not 1 <= pos <= n):
      raise ValueError("target_position must be 'all' or a 1-based position")
    ctx["positions"] = list(range(n)) if pos == "all" else [pos - 1]
    ctx["masked"] = kwargs.get("causal_mask", False)
    if ctx.masked and ctx.positions == [0]:
      raise ValueError("Choose a position after the first to practice masked attention")
    ctx["X"] = rand(ctx, n, d)
    for name in ("Q", "K", "V"):
      ctx[f"W_{name}"] = rand(ctx, d, d)
      ctx[name] = ctx.X @ ctx[f"W_{name}"]
    scores = ctx.Q @ ctx.K.T / np.sqrt(d)
    if ctx.masked:
      scores[np.triu_indices(n, 1)] = -np.inf
    ctx["weights"] = softmax(scores)
    ctx["output"] = ctx.weights @ ctx.V
    return ctx

  @classmethod
  def is_interesting_ctx(cls, ctx):
    return (np.ptp(ctx.V, axis=0).max() > 0 and
            any(np.ptp(ctx.weights[i, :i + 1] if ctx.masked else ctx.weights[i]) > 0.1
                for i in ctx.positions) and
            all(np.max(ctx.weights[i]) < 0.995 for i in ctx.positions if not ctx.masked or i > 0))

  @classmethod
  def _build_body(cls, ctx):
    positions = ", ".join(str(i + 1) for i in ctx.positions)
    body = ca.Section([ca.Paragraph([
      "Each row of X is a token embedding. Compute Q, K, V, then the attention "
      f"weights and output at position(s) {positions}. "
      + ("Use a causal mask: each position can attend to itself and earlier positions. "
         if ctx.masked else "Use unmasked scaled dot-product self-attention. ")
      + "Enter vector components left to right; subscripts on Q, K, V denote rows.",
    ])])
    names = ("X", "W_Q", "W_K", "W_V")
    body.add_element(ca.Table(headers=[ca.Equation(n, inline=True) for n in names],
                              data=[[mat(ctx[n]) for n in names]]))
    cls.precision(body)
    groups = [(f"{name}_{{{i + 1}}}", ctx[name][i])
              for name in ("Q", "K", "V") for i in range(len(ctx.X))]
    groups += [(f"\\alpha_{{{i + 1}}}", ctx.weights[i]) for i in ctx.positions]
    groups += [(f"z_{{{i + 1}}}", ctx.output[i]) for i in ctx.positions]
    return body, answer_table(body, groups)

  @classmethod
  def _build_explanation(cls, ctx):
    section = ca.Section([ca.Paragraph([
      "The same learned matrices act on every token. Each row of X multiplies "
      "each projection matrix to produce a query, key, and value.",
    ])])
    for name in ("Q", "K", "V"):
      section.add_element(ca.MathExpression([
        f"{name} = X W_{name} = ", ca.Matrix(ctx.X, bracket_type="b"),
        r" \cdot ", ca.Matrix(ctx[f"W_{name}"], bracket_type="b"),
        " = ", ca.Matrix(ctx[name], bracket_type="b"),
      ]))
    for i in ctx.positions:
      section.add_element(ca.Paragraph([f"Position {i + 1}: row {i + 1} of Q is the query."]))
      allowed = list(range(i + 1 if ctx.masked else len(ctx.X)))
      attention_solution(section, ctx.Q[i], ctx.K, ctx.V, ctx.weights[i], ctx.output[i], allowed)
    return section, []
