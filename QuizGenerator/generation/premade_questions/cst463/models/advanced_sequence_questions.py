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


class PrintResponseSpace(ca.Leaf):
  """An unruled writing area for a scalar, vector, or matrix response."""

  def __init__(self, label, components):
    super().__init__(label)
    self.label = ca.Equation(label, inline=True)
    self.components = components

  def render_typst(self, **kwargs):
    height = "1.5cm" if self.components > 1 else "1.1cm"
    return (
      f"#block(width: 100%, height: {height}, above: 0.1cm, below: 0pt)["
      f"{self.label.render('typst', **kwargs)} = ]"
    )

  def render_latex(self, **kwargs):
    return (
      r"\noindent\parbox{0.93\linewidth}{"
      + self.label.render("latex", **kwargs) + r" = \vspace{1.2cm}}\par\medskip"
    )

  def render_html(self, **kwargs):
    return ""

  def render_markdown(self, **kwargs):
    return ""


class PrintAnswerTable(ca.Table):
  """A compact answer table with room to write in each row."""

  def render_typst(self, **kwargs):
    return super().render_typst(**kwargs).replace(
      "  align: left,", "  align: left,\n  inset: (x: 8pt, y: 12pt),").replace(
        f"columns: {len(self.headers)},",
        "columns: (auto, 1fr)," if len(self.headers) == 2 else "columns: (auto, 1fr, 1fr),"
      ).replace("#box(table(", "#block(width: 100%, table(")


def answer_table(body, groups, *, tabular=False):
  """One Canvas input and one unruled print writing area per vector."""
  answers, rows, print_prompts = [], [], []
  for label, values in groups:
    values = np.atleast_1d(values)
    answer = (ca.AnswerTypes.CompactVector([float(v) for v in values], label="")
              if len(values) > 1 else ca.AnswerTypes.Float(float(values[0]), label=""))
    answers.append(answer)
    label_element = ca.Equation(label, inline=True)
    rows.append([label_element, answer])
    print_prompts.append(PrintResponseSpace(label, len(values)))
  body.add_element(ca.OnlyHtml([ca.Table(data=rows)]))
  if tabular:
    body.add_element(ca.OnlyLatex([PrintAnswerTable(
      headers=["Quantity", "Answer"],
      data=[[ca.Equation(label, inline=True), "                              "] for label, _ in groups],
    )]))
  else:
    body.add_element(ca.OnlyLatex(print_prompts))
  return answers


def matrix_answer(body, label, values):
  """Match the matrix-multiplication questions: one input per matrix cell."""
  values = np.atleast_2d(values)
  grid = [[ca.AnswerTypes.Float(float(value), label="") for value in row] for row in values]
  body.add_element(ca.OnlyHtml([
    ca.Paragraph([ca.Equation(label, inline=True), " ="]),
    ca.Table(data=grid, padding=True),
  ]))
  body.add_element(ca.OnlyLatex([
    PrintResponseSpace(label, values.size),
  ]))
  return [answer for row in grid for answer in row]


class NumericalExercise(Question):
  def __init__(self, *args, **kwargs):
    kwargs.setdefault("topic", Question.Topic.ML_OPTIMIZATION)
    super().__init__(*args, **kwargs)

  @staticmethod
  def precision(body, *, vectors=True):
    body.add_element(ca.OnlyHtml([ca.Paragraph([
      "Keep full precision in intermediate calculations. Round submitted answers "
      "to four decimal places. " + (
        "Enter each vector in one field, in component order." if vectors else
        "Fill each matrix cell with one number."
      ),
    ])]))


def attention_solution(section, q, keys, values, weights, output, allowed, position=None):
  scores = keys @ q / np.sqrt(len(q))
  section.add_element(ca.Paragraph([
    "1. Scores: multiply the query row by the transposed key matrix and scale "
    "by the square root of the key dimension. Each resulting entry matches one key.",
  ]))
  if len(allowed) != len(keys):
    section.add_element(ca.Paragraph([
      "Keep only keys at allowed positions " + ", ".join(str(j + 1) for j in allowed)
      + "; future positions are masked before softmax and receive weight zero.",
    ]))
  section.add_element(ca.MathExpression([
    ca.Equation(f"\\text{{scores}} = \\frac{{1}}{{\\sqrt{{{len(q)}}}}}", inline=True),
    ca.Matrix([q], bracket_type="b"), r" \cdot ",
    ca.Matrix(keys[allowed].T, bracket_type="b"), " = ",
    ca.Matrix([np.round(scores[allowed], 4)], bracket_type="b"),
  ]))
  j = allowed[0]
  terms = " + ".join(f"({fmt(a)})({fmt(b)})" for a, b in zip(q, keys[j]))
  section.add_element(ca.Paragraph([f"For example, the score for source position {j + 1} is:"]))
  section.add_element(ca.Equation(
    f"\\text{{score}}_{{{j + 1}}} = \\frac{{{terms}}}{{\\sqrt{{{len(q)}}}}} = {fmt(scores[j])}"
  ))
  denom = " + ".join(f"e^{{{fmt(scores[j])}}}" for j in allowed)
  section.add_element(ca.Paragraph([
    "2. Weights: softmax exponentiates the allowed scores and divides by their "
    "total, so the weights add up to one. For the same source position:",
  ]))
  section.add_element(ca.Equation(
    f"\\alpha_{{{j + 1}}} = \\frac{{e^{{{fmt(scores[j])}}}}}{{{denom}}} = {fmt(weights[j])}"
  ))
  section.add_element(ca.MathExpression([
    ca.Equation(r"\alpha =", inline=True),
    ca.Matrix([np.round(weights, 4)], bracket_type="b"),
  ]))
  section.add_element(ca.Paragraph([
    "3. Context: multiply the weight row by V. This blends whole value vectors; "
    "the keys determined the weights, while the values supply the output.",
  ]))
  label = "c" if position is None else f"x'_{{{position}}}"
  section.add_element(ca.MathExpression([
    ca.Equation(label + r" = \alpha V =", inline=True),
    ca.Matrix([np.round(weights, 4)], bracket_type="b"), r" \cdot ",
    ca.Matrix(values, bracket_type="b"), " = ",
    ca.Matrix([np.round(output, 4)], bracket_type="b"),
  ]))
  terms = " + ".join(f"({fmt(weights[j])})({fmt(values[j, 0])})" for j in allowed)
  component = "c_1" if position is None else f"x'_{{{position},1}}"
  section.add_element(ca.Paragraph(["For example, the first output component uses the first column of V:"]))
  section.add_element(ca.Equation(f"{component} = {terms} = {fmt(output[0])}"))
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
      "Compute the scaled dot-product scores, attention weights α, and context "
      "vector c. Rows of K and V are the key and value vectors for each source position.",
    ])])
    body.add_element(ca.Table(headers=["Query q", "Keys K", "Values V"],
                              data=[[mat(ctx.q), mat(ctx.K), mat(ctx.V)]]))
    cls.precision(body)
    return body, answer_table(body, [(r"\text{scores}", ctx.scores), (r"\alpha", ctx.weights), ("c", ctx.output)])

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
      "γ = 1 and shift β = 0. Vectors shown in the table are column vectors. "
      "Call the result of the first add-and-norm u, and the final token vector x′.",
    ])])
    names = [("x", ctx.x), ("a", ctx.a)]
    groups = [("x+a", ctx.residual), ("u", ctx.u)]
    if ctx.full_block:
      names += [("W_1", ctx.W1), ("b_1", ctx.b1), ("W_2", ctx.W2), ("b_2", ctx.b2)]
      groups += [("W_1u+b_1", ctx.pre), (r"\mathrm{ReLU}(W_1u+b_1)", ctx.relu),
                 (r"\mathrm{FFN}(u)", ctx.ffn), (r"u+\mathrm{FFN}(u)", ctx.second), ("x'", ctx.z)]
    # Keep all given values on one row, ahead of the formulas and working space.
    body.add_element(ca.Table(
      headers=[ca.Equation(n, inline=True) for n, _ in names],
      data=[[mat(v.reshape(-1, 1) if v.ndim == 1 else v) for _, v in names]],
    ))
    body.add_element(ca.Paragraph([ca.Equation(r"u = \mathrm{LayerNorm}(x+a)", inline=True)]))
    if ctx.full_block:
      body.add_element(ca.Paragraph([ca.Equation(
        r"x' = \mathrm{LayerNorm}(u + W_2\mathrm{ReLU}(W_1u+b_1)+b_2)", inline=True)]))
    body.add_element(ca.Paragraph([
      "Give the following intermediate vectors and the normalized result. "
      "Write each vector in component order; row-vector notation is fine in the answer table.",
    ]))
    cls.precision(body)
    return body, answer_table(body, groups, tabular=True)

  @classmethod
  def _build_explanation(cls, ctx):
    section = ca.Section([ca.Paragraph([
      "First add the original token vector back to its attention output. This "
      "residual preserves the token's original information.",
    ])])
    section.add_element(ca.MathExpression(["x+a = ", ca.Matrix(ctx.x + ctx.a, bracket_type="b")]))
    stages = [("u", ctx.residual, ctx.u)]
    if ctx.full_block:
      stages.append(("x'", ctx.second, ctx.z))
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
          ca.Equation(r"\mathrm{ReLU}(W_1u+b_1) =", inline=True),
          ca.Matrix(np.round(ctx.relu, 4), bracket_type="b"),
        ]))
        section.add_element(ca.MathExpression([
          ca.Equation(r"\mathrm{FFN}(u) =", inline=True), ca.Matrix(ctx.W2, bracket_type="b"),
          r" \cdot ", ca.Matrix(np.round(ctx.relu, 4), bracket_type="b"),
          " + ", ca.Matrix(ctx.b2, bracket_type="b"),
          " = ", ca.Matrix(np.round(ctx.ffn, 4), bracket_type="b"),
        ]))
        section.add_element(ca.MathExpression([
          ca.Equation(r"u+\mathrm{FFN}(u) =", inline=True),
          ca.Matrix(np.round(ctx.second, 4), bracket_type="b"),
        ]))
      section.add_element(ca.Paragraph([
        "Layer normalization uses the mean μ and variance σ² of this token's "
        "own components. It does not use statistics from other tokens:",
      ]))
      terms = " + ".join(f"({fmt(v)})" for v in source)
      section.add_element(ca.Equation(f"\\mu = \\frac{{{terms}}}{{{len(source)}}} = {fmt(source.mean())}"))
      squares = " + ".join(f"({fmt(v)}-({fmt(source.mean())}))^2" for v in source)
      section.add_element(ca.Equation(f"\\sigma^2 = \\frac{{{squares}}}{{{len(source)}}} = {fmt(source.var())}"))
      section.add_element(ca.Paragraph([
        "Subtract this mean from each component and divide by the square root "
        "of variance plus ε. The scale and shift are 1 and 0. For the first component:",
      ]))
      section.add_element(ca.Equation(
        f"{label}_1 = \\frac{{{fmt(source[0])} - ({fmt(source.mean())})}}"
        f"{{\\sqrt{{{fmt(source.var())} + 0.00001}}}} = {fmt(output[0])}"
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
    return body, answer_table(body, [(f"\\text{{Loss at position {i + 1}}}", v) for i, v in enumerate(ctx.losses)] +
                              [(r"\text{Mean loss } L", ctx.loss), (r"\text{Perplexity}", ctx.perplexity)], tabular=True)

  @classmethod
  def _build_explanation(cls, ctx):
    section = ca.Section([ca.Paragraph([
      "At each position, use the probability assigned to the actual next token, "
      "even when another token was more probable. Its loss is the negative natural logarithm.",
    ])])
    for i, (p, loss) in enumerate(zip(ctx.selected, ctx.losses), 1):
      section.add_element(ca.Equation(f"\\text{{Loss at position {i}}} = -\\ln({fmt(p)}) = {fmt(loss)}"))
    terms = " + ".join(fmt(v) for v in ctx.losses)
    section.add_element(ca.Equation(f"L = \\frac{{{terms}}}{{{len(ctx.losses)}}} = {fmt(ctx.loss)}"))
    section.add_element(ca.Equation(f"\\text{{Perplexity}} = e^L = e^{{{fmt(ctx.loss)}}} = {fmt(ctx.perplexity)}"))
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
      f"Learning rate α = {fmt(ctx.eta)}; discount γ = {fmt(ctx.discount)}.",
    ]))
    initial_table = ca.Table(headers=["State", "Q(left)", "Q(right)"],
                             data=[[s, *[fmt(v) for v in row]] for s, row in ctx.initial.items()])
    transition_table = ca.Table(headers=["Step", "State", "Action", "Reward", "Next state"], data=[
      [i, t["state"], ("left", "right")[t["action"]], t["reward"], t["next_state"] or "terminal"]
      for i, t in enumerate(ctx.traces, 1)
    ])
    body.add_element(ca.SideBySide(initial_table, transition_table,
                                   left_label="Initial Q-values", right_label="Observed transitions"))
    cls.precision(body)
    answers, rows = [], []
    for i, trace in enumerate(ctx.traces, 1):
      pair = [ca.AnswerTypes.Float(trace[k], label="") for k in ("target", "updated")]
      answers.extend(pair)
      rows.append([i, *pair])
    body.add_element(ca.OnlyHtml([ca.Table(headers=["Step", "Target", "Updated Q-value"], data=rows)]))
    body.add_element(ca.OnlyLatex([PrintAnswerTable(
      headers=["Step", "Target", "Updated Q-value"],
      data=[[i, "                    ", "                              "] for i in range(1, len(rows) + 1)],
    )]))
    return body, answers

  @classmethod
  def _build_explanation(cls, ctx):
    section = ca.Section([ca.Paragraph([
      "For each move: read its old Q-value; find and discount the best next-state "
      "value; add the reward to get the target; subtract the old estimate to get "
      "the surprise; multiply by α; add that adjustment to the old estimate. "
      "Use earlier updates immediately. Only the selected entry changes. "
      "Below, each state’s pair is (Q(left), Q(right)).",
    ])])
    table = {state: list(values) for state, values in ctx.initial.items()}
    for i, t in enumerate(ctx.traces, 1):
      action = ("left", "right")[t["action"]]
      future = ctx.discount * t["best"]
      surprise = t["target"] - t["old"]
      adjustment = ctx.eta * surprise
      section.add_element(ca.Paragraph([
        ca.Text(f"Step {i}: {t['state']}, {action}", emphasis=True),
        f"; reward {t['reward']}; "
        + ("terminal." if t["next_state"] is None else f"next state {t['next_state']}."),
      ]))
      section.add_element(ca.Paragraph([
        f"1. Old Q({t['state']}, {action}) = {fmt(t['old'])}.",
      ]))
      if t["next_state"] is None:
        section.add_element(ca.Paragraph([
          "2. Terminal: future value = 0. The terminal reward still counts.",
        ]))
      else:
        section.add_element(ca.Paragraph([
          f"2. At {t['next_state']}, best = max({fmt(t['next_values'][0])}, "
          f"{fmt(t['next_values'][1])}) = {fmt(t['best'])}; "
          f"discounted = {fmt(ctx.discount)} × ({fmt(t['best'])}) = {fmt(future)}.",
        ]))
      section.add_element(ca.Paragraph([
        f"3. Target = reward + discounted value = {t['reward']} + ({fmt(future)}) = {fmt(t['target'])}.",
      ]))
      section.add_element(ca.Paragraph([
        f"4. Surprise = target − old = {fmt(t['target'])} − ({fmt(t['old'])}) = {fmt(surprise)}.",
      ]))
      section.add_element(ca.Paragraph([
        f"5. Adjustment = α × surprise = {fmt(ctx.eta)} × ({fmt(surprise)}) = {fmt(adjustment)}.",
      ]))
      section.add_element(ca.Paragraph([
        f"6. New Q = old + adjustment = {fmt(t['old'])} + ({fmt(adjustment)}) = {fmt(t['updated'])}.",
      ]))
      table[t["state"]][t["action"]] = t["updated"]
      snapshot = "; ".join(f"{state}: ({fmt(values[0])}, {fmt(values[1])})"
                           for state, values in table.items())
      section.add_element(ca.Paragraph(["Updated table: " + snapshot + "."]))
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
      f"weights and output for token position(s) {positions} (numbered starting at 1). "
      + ("Use a causal mask: each position can attend to itself and earlier positions. "
         if ctx.masked else "Use unmasked scaled dot-product self-attention. ")
      + "Fill in the matrices below. Rows correspond to token positions; "
      "For each requested position i, use row i of Q as the query against the rows of K. "
      "List attention weights in source-token order, then compute x′ᵢ as their weighted sum of the rows of V.",
    ])])
    names = ("X", "W_Q", "W_K", "W_V")
    body.add_element(ca.Table(headers=[ca.Equation(n, inline=True) for n in names],
                              data=[[mat(ctx[n]) for n in names]]))
    cls.precision(body, vectors=False)
    answers = []
    for name in ("Q", "K", "V"):
      answers.extend(matrix_answer(body, name, ctx[name]))
    for i in ctx.positions:
      body.add_element(ca.Paragraph([f"Use the query for token {i + 1} (row {i + 1} of Q):"]))
      answers.extend(matrix_answer(body, r"\text{Attention weights}", ctx.weights[i]))
      answers.extend(matrix_answer(body, f"x'_{{{i + 1}}}", ctx.output[i]))
    return body, answers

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
      attention_solution(section, ctx.Q[i], ctx.K, ctx.V, ctx.weights[i], ctx.output[i], allowed,
                         position=i + 1)
    return section, []
