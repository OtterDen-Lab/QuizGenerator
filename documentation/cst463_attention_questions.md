# CST463 attention and reinforcement-learning exercises

Preview all five with:

```sh
uv run quizgen generate --allow-generator --yaml example_files/cst463_attention_test.yaml --num-pdfs 1
```

Every question uses seeded contexts and filters out trivial generated cases.
Calculations retain full precision; final numeric entries use the standard
four-decimal answer convention. Canvas instructions describe this explicitly.
The test YAML gives each question a page of workspace. Canvas uses one compact
vector answer field per vector; remove trailing decimal zeros after rounding.
PDFs show a roomy labeled response box for each vector, rather than individual
component boxes. Scalar answers receive smaller response boxes.
Self-attention instead uses matrix-shaped Canvas input grids for Q, K, V and
single-row grids for the requested attention weights and output vectors.

| Registry name | Configuration (defaults) |
|---|---|
| `cst463.attention.forward-pass` | `seq_len: 3` (2–5), `key_dimension: 2`, `value_dimension: 2` (1–4), `shared_keys_values: false` |
| `cst463.attention.self-attention` | `seq_len: 3` (2–4), `dimension: 2` (1–3), `target_position: 2` (1-based position or `all`), `causal_mask: false` |
| `cst463.transformer.finish-block` | `dimension: 3` (3–4), `hidden_dimension: 4` (2–6), `full_block: true` |
| `cst463.language-model.perplexity` | `sequence_length: 4` (2–6), `vocabulary_size: 3` (2–5) |
| `cst463.rl.q-learning` | `num_steps: 3` (1–6) |

For self-attention, all Q/K/V rows are computed in either variation; only the
requested positions' attention weights and outputs are entered. Use
`target_position: all` for longer practice and `causal_mask: true` for the
masked variation. A first-position-only masked exercise is rejected because
its answer is always just its own value vector.

Transformer exercises follow the lectures' post-norm order, use population
variance, epsilon 0.00001, and normalization scale 1 and shift 0. Set
`full_block: false` to ask only for the first residual sum and layer norm.

Q-learning uses α for learning rate and γ for discount, matching lecture 22.
Its initial Q-table and observed transitions appear side by side in PDF output.
Updates are immediate and ordered; the last transition is
terminal. Learning rates are 0.25 or 0.5; discounts are 0.5 or 0.9.
Q-learning feedback shares the explanation of the six update stages once,
then shows every numeric substitution and updated table as compact text.
This avoids repeated styled tables and keeps feedback below a 3,800-byte
test budget for the supported step counts. Upload probes indicated a size
issue: feedback below 4 KB succeeded while approximately 7 KB failed, even
as plain text; the exact Canvas cutoff has not been established.

The earlier matrix-based attention exercise remains available as
`cst463.attention.legacy-forward-pass`; the original registry name now selects
the single-query exercise aligned with lecture 18.

## Diagnosing Canvas feedback errors

Inspect feedback variants locally without network requests:

```sh
uv run python scripts/diagnose_qlearning_upload.py
```

To upload the probes, run:

```sh
uv run python scripts/diagnose_qlearning_upload.py --course-id 33852 --prod --seed 123
```

This creates one unpublished practice quiz and tries eight feedback variants
against identical question bodies and answers. Each request is attempted once;
failures print the HTTP status and an excerpt of the response. Successful
probes remain in that diagnostic quiz for inspection. The variants isolate
empty/short feedback, size, plain text, tables, and math markup. No existing
questions are edited or removed.
