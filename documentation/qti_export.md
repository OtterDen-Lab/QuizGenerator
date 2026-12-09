# Experimental Canvas QTI export

Use `quizgen generate --yaml quiz.yaml --qti-variations N` to write a Canvas Classic Quiz QTI 1.2 ZIP in `out/`. Canvas uses a QTI 1.2 dialect for imports; generic QTI 2.1 choice interactions are otherwise imported as Multiple Answers.

The exporter supports single-choice, select-all-that-apply (multiple answers), dropdown, fill-in-the-blank, and matching interactions. Fill-in-the-blank and dropdown questions use Canvas's bracket placeholders and `response_lid` answer mappings. It rejects essays and mixed interactions before producing a package.

Choice options may be supplied as one answer with distractors or as separate
answers carrying correct/incorrect flags, as in `LanguageQuestion`. Every option
is retained, including incorrect choices. Multiple correct choices produce
Canvas `multiple_answers_question` metadata, one response with
`rcardinality="Multiple"`, and Canvas-style positive/negated scoring conditions.
A single correct choice produces `multiple_choice_question` with single
cardinality. Conflicting correctness for the same option text and choice sets
without any correct options are rejected explicitly. This applies to both quiz
and question-bank exports.

Choice strings are exported as escaped HTML so literal grammar symbols such as
`<object>` remain visible instead of becoming HTML elements. To generate a local
language-question import package, including an empty-string regression example:

```sh
quizgen generate --yaml example_files/cst334_language_review.yaml --qti-variations 1 --seed 334
```

This writes `out/CST_334_Language_Question_Review-canvas-qti.zip` without uploading.
Import it into a test course and preview the choices, including strings containing
angle brackets. Existing imported questions are unchanged. Versioned bank reuse
can also retain previously imported questions; verify that a replacement bank is
freshly generated before using it.

By default, each generated variation is imported as an individual Canvas question.
Exported quizzes allow unlimited attempts by default, in both flat and grouped
mode (`cc_maxattempts` is `unlimited`). Regenerate and import a package to apply
this setting; existing Canvas quizzes are not modified automatically.
Verify the resulting package in the target Canvas instance before using it for an assessment.

## Experimental variation groups

Add `--qti-group-variations` to put each question definition's candidates into
one named group that selects one candidate by default. Use `--qti-pick-count K`
to select K candidates per group. This follows the nested section,
`selection_number`, and `selection_extension/points_per_item` structure in
[Canvas's own QTI exporter](https://github.com/instructure/canvas-lms/blob/master/lib/cc/qti/qti_generator.rb#L346-L380).
It targets Classic Quizzes; successful import on your Canvas instance still
needs to be verified. The default flat export is unchanged.

Start with the small import test:

```sh
uv run quizgen generate --allow-generator \
  --yaml example_files/cst463_qti_groups_test.yaml \
  --qti-variations 3 --qti-group-variations --seed 123
```

This creates `out/CST463_QTI_Group_Import_Test-canvas-qti.zip`. Import it as a
QTI ZIP into Canvas, or add `--qti-upload --course-id 33852 --prod` to the
command to use the existing content-migration upload path.

Expected result:

- One quiz titled **CST463 QTI Group Import Test**.
- **Attention**: pick one of three candidates, worth 1 point.
- **Perplexity**: pick one of three candidates, worth 2 points.
- Each student attempt presents two questions, worth 3 points total.

Check the groups' selection counts and points in the editor. Preview the quiz
to confirm it presents two questions, and inspect feedback and scoring. Multiple
previews can select the same candidates by chance.

To select three of ten variations per topic quiz:

```sh
uv run quizgen generate --allow-generator \
  --yaml example_files/cst463.yaml \
  --qti-variations 10 --qti-group-variations --qti-pick-count 3 \
  --qti-upload --course-id 33852 --prod
```

`--qti-pick-count` defaults to 1 and must be between 1 and the number of
variations. Non-default pick counts require `--qti-group-variations`.
The same count applies to every generated group. Point values remain per
selected question: selecting three 2-point candidates makes that group worth
6 points. In a combined five-topic quiz, picking three per group presents
15 questions; in `cst463.yaml` each separately named quiz presents three.

The prototype supports one selection group per standalone question definition.
Existing YAML question groups are explicitly rejected in this mode; per-group
pick-count overrides and nested selection semantics are future work. Variations are
seeded samples, not guaranteed to have distinct numeric values.

## Versioned question banks (Classic Quizzes)

Use bank references when uploading a quiz to keep its editor compact:

```sh
quizgen generate --yaml quiz.yaml --num-canvas 10 --canvas-banks --course-id 12345 --prod
```

`--canvas-banks` opts into course-local banks for premade questions, including configured variants.
`--bank-size` defaults to 100 candidates. Banks use the installed QuizGenerator
version and canonical registered name, for example
`0.33.0 : cst463.cnn.output-size`. Aliases resolve to the registered name.
The default upload behavior remains available without `--canvas-banks`.

Each eligible question becomes a group drawing one question from its bank,
with the YAML name, order, and points. The uploader reuses a matching bank
only when its reported count meets `--bank-size`; otherwise it imports the
missing candidates through QTI and verifies the count before linking it.
New-bank packages contain a named object bank rather than an assessment.
Top-up packages target the existing bank ID and use Canvas's default-bank
migration alias as their object-bank identifier. This keeps Canvas's quiz
preprocessing from assigning the questions to a separate bank.
Older version banks remain available for existing quizzes.

Configured definitions use a separate bank named
`VERSION : REGISTERED-NAME : key=value,key=value`. For example, a Q-learning
question with `num_steps: 5` uses a different bank from the default question or
one with `num_steps: 3`. For example:
`0.34.0 : cst463.rl.q-learning : num_steps=5`. Explicit generation options
are sorted by key, with comma-separated `key=value` pairs instead of a hash.
Values use compact JSON: strings are quoted, booleans use `true`/`false`, and
nested mappings are sorted too. Titles longer than 255 characters fall back
to inline upload with an explanation; configurations are never silently truncated. YAML mapping order does not matter, and equivalent top-level
and `kwargs` forms resolve to the same bank. Top-level options take precedence,
matching quiz parsing. Topic, tags, points, names, and PDF spacing do not affect
bank identity. Configurations are also passed to question generation; they are
not just labels. Explicit options equal to class defaults still receive a
configured bank; omitted options retain the existing default bank names.

Patchwork questions (FromText, FromYaml, FromGenerator), custom classes, and
existing YAML question groups retain inline uploads. Replay-specific options,
runtime diagnostic overrides, and configurations that cannot be represented
safely as JSON also retain inline uploads. The log gives a specific reason for
each fallback. Supported configuration values are strings, booleans, finite
numbers, nulls, lists, and mappings with string keys. List order and scalar types
remain significant. `--num-canvas` controls inline variations; `--bank-size`
controls bank capacity independently. Candidates are sampled variations,
not a guarantee of 100 distinct question contents.

To prepare all eligible banks required by a YAML file without creating quizzes:

```sh
quizgen banks --yaml quiz.yaml --course-id 12345 --prod
```

To inspect the same plan without importing banks or creating quizzes:

```sh
quizgen banks --status --yaml quiz.yaml --bank-size 100 --course-id 12345 --prod
```

Status lists each quiz/question, the exact bank title, current and required
counts, bank ID, and an action: `reuse`, `create`, `grow`, `ambiguous`, or `inline`.
Configured questions show their option values; inline and ambiguous rows explain
why they cannot use a bank automatically. The plan and uploader share the same
matching logic. Status does not audit existing quizzes; it checks the banks
required by the supplied YAML against the target course's current bank list.

Both commands use the currently installed code version and support `--env`
(including `~/` paths). They skip inline-only definitions and do not enumerate
every registered type. The test Canvas instance is used unless `--prod` is
supplied. Status needs permission to read banks and counts; preparation also
needs content migration permissions, and uploads need quiz/group creation.
New Quizzes item banks are outside this workflow.

## Audit existing quizzes for older bank references

```sh
quizgen banks --audit --course-id 33852 --bank-size 100 \
  --json-output out/bank-audit.json
```

This read-only course audit does not require a YAML file. Add `--prod` to use
production Canvas. `--audit` and `--status` are separate modes: audit inspects
existing quizzes; status checks the banks required by a YAML definition.
`--json-output` is optional and is only available with `--audit`.

The audit lists active course-local banks once and compares their named versions
to the installed QuizGenerator version using numeric version ordering (including
prereleases). If no older banks exist, it skips quiz scanning. Otherwise it streams
the course's quiz listing and makes one groups request per quiz, without fetching
question bodies or variations. References to unlisted banks (such as account-level
banks) are outside this audit's scope. Unrecognized bank titles are counted and
included in the JSON inventory, but excluded from automatic version matching.

The terminal report uses two Rich tables: an older-bank summary (version,
class/configuration, question count, distinct quiz count, and replacement status),
followed by a quiz/group usage table with old/new bank IDs, publication state,
pick counts, points, and status. Multiple groups in one quiz count as one quiz
in the bank summary. Unreferenced older banks remain visible as not assessed.
Full referenced-bank names, candidate capacities, and deduplicated quiz links
appear below the tables so narrow terminals do not lose important details.
Incomplete audits label usage counts as observations rather than confirmed
absence of use. JSON export retains the complete structured inventory.

For each older-bank reference the report includes the quiz title/link and ID,
published state, group name/ID/position, pick count, points, and original bank
metadata. Current-version replacements must have the same registered class and
exact configuration suffix. A missing configuration suffix means the default
configuration; it is never matched to an explicitly configured bank.

Replacement statuses are:

- `available`: exactly one current-version bank has sufficient capacity.
- `missing`: no matching current-version bank exists.
- `undersized`: the matching bank has too few questions.
- `ambiguous`: multiple current-version banks match; no candidate is selected.
- `unknown_size`: the matching bank's count was not available.

Capacity must meet both `--bank-size` (default 100) and the group's pick count.
Older library versions do not necessarily mean the question content changed.
Newer-than-installed banks are not suggested as replacements, and older banks
with no current-version replacement are still reported when referenced.

The JSON inventory has a schema version, timestamp, course and target version,
scope, older bank inventory, reference records and replacement candidates, scan
counts, errors, and a `complete` flag. Unreferenced older banks remain in its
`older_banks` inventory. Permission/network failures are reported explicitly;
a group failure does not prevent scanning other quizzes, and a later quiz-page
failure preserves earlier results. Incomplete scans exit with code 1 after
writing the available JSON results. Completed audits exit with code 0 even when
older references are found. Review `complete` before treating an inventory as
exhaustive within its stated scope.

Future work: use the reviewed audit inventory to plan selective quiz updates.
Canvas's group update endpoint does not accept a replacement bank ID, so group
replacement and preservation of order/points/pick count need separate validation,
including behavior for published quizzes and existing submissions. This command
does not create banks, replace groups, or delete old banks.

Run the bank and QTI regression checks with:

```sh
python -m pytest tests/test_bank_audit.py tests/test_question_banks.py tests/test_qti_export.py tests/test_canvas_ordering.py tests/test_canvas_payloads.py
```
