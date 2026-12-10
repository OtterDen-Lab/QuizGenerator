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

Bank discovery follows Canvas's `Link: rel="next"` pagination header rather than
inferring more pages from the number of banks returned. Some Canvas deployments
return the entire list, including more than 100 banks, without paginating it.
The log shows each page fetch and the number of active banks collected. Repeated
pages or next-page links stop with an explicit error instead of looping. You can
check bank discovery without creating quizzes using `quizgen banks --status`.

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

## Audit all course question banks

```sh
quizgen banks --audit --course-id 34426 --prod \
  --json-output out/bank-audit.json
```

This read-only audit inventories every active course-local bank, including
unmanaged banks, current/newer-version banks, and banks with no observed uses.
No YAML file is required. `--status` continues to check the bank readiness of a
YAML definition; `--audit` checks the course's existing banks and quizzes.

The Rich table has these columns:

| Column | Meaning |
| --- | --- |
| Question bank name | Full Canvas bank title and ID |
| Uses | Number of observed quiz-group references, including multiple groups within one quiz |
| Managed | Whether the title follows our version/class/configuration naming convention |
| Can roll forward | Whether a unique current-version bank with matching class/configuration and sufficient capacity exists |
| Referenced quizzes | Distinct quiz names and IDs using the bank |
| Safely delete? | No for referenced banks; Unknown if the scan is incomplete; Candidate* if no local references were found |

Management is inferred from names, not proven ownership. Roll-forward candidates
must match the exact class/configuration suffix. Required capacity is the maximum
of `--bank-size` (default 100) and all observed pick counts for the source bank.
Missing, ambiguous, undersized, and unknown-size targets are reported. Current
and newer banks are not rolled backward. Unreferenced older banks are assessed
too. Older library versions do not necessarily mean question content changed.

The audit lists banks once, then streams all local Classic Quizzes and makes one
groups request per quiz. It scans even when no older or managed banks exist,
because current and unmanaged banks may still be in use. Question bodies and
variations are not downloaded. After the inventory, a **Quiz update review**
section groups older managed-bank references by quiz. Each quiz has its own
link and a table of affected groups, current banks, proposed banks/capacities,
and review status. Available replacements are labeled "Ready for review";
missing, undersized, ambiguous, or unknown-size targets show explicit blockers.
Only groups with older managed banks appear here. A version difference is a
potential update, not proof that the question content changed or that an update
is required. Incomplete scans label candidates accordingly.

Other referenced quizzes appear separately with their observed current, newer,
or unmanaged bank usage and their links. Bank-link health is assessed separately
from whether a bank uses the current library version. There is no detached bank-detail dump or unqualified quiz
link list. Full inventories, deletion reasons, and per-group metadata remain
available in JSON, with no schema change for this presentation update.

### Broken and unverified bank links

The same audit checks each bank-linked quiz group, including current-version and
unmanaged banks. An older bank is not a broken link merely because its version
is old. Bank state and counts from the course inventory are reused; bank IDs
outside that inventory are looked up individually with question counts, once
per distinct bank ID across the audit. No question bodies are fetched.

A **Broken bank links** section groups confirmed problems by quiz, with its
link, affected group, bank ID/name, and impact:

- `deleted`: the bank lookup confirms a deleted bank.
- `insufficient_questions`: the active bank has fewer questions than the group
  picks (including an empty bank with a positive pick count).

A separate **Bank links that could not be verified** section reports:

- `not_found`: Canvas returned 404. The bank may be missing or hidden by permissions;
  this is not treated as confirmed deletion.
- `inaccessible`: access was denied; existence and usability cannot be confirmed.
- `unknown_size` or `unknown_state`: the returned metadata cannot confirm usability.
- `lookup_failed`: a network, rate-limit, or unexpected response prevented checking.

Readable active banks outside the course inventory are shown as verified healthy
when they can supply the group's picks. Their absence from the local list does
not make them broken. Counts are a snapshot, not a guarantee against later edits.
Groups with no bank ID are inline groups and are not classified as broken links.

JSON adds `link_checks` for every checked group, `broken_references` for confirmed
problems, `unverified_references` for inconclusive checks, and `bank_links_complete`.
Each reference also receives bank-link status, reason, resolved name/count, and
`bank_link_broken` (true, false, or null). These are additive schema-version-2
fields. A failed lookup marks `complete` false and exits with code 1; ordinary
404/access-denied findings keep the inventory scan complete but set
`bank_links_complete` false. Confirmed broken links are findings, not scan errors.
Always inspect both completion flags before treating an audit as a clean bill of
health. The audit does not repair links or change quizzes.

**Candidate is a review status, not a guarantee that deletion is safe.** The
course audit cannot rule out cross-course bank references or other retention
needs. `can_safely_delete` is false for known local uses and null otherwise;
it is never true based solely on a local zero-use count. Incomplete scans cannot
identify deletion candidates. No banks are deleted and no quiz groups are
updated by this command.

JSON schema version 2 adds a `banks` inventory for all course banks, with managed
state, group use counts, distinct quiz counts/lists, roll-forward assessment,
and deletion status/reason. `references` now includes managed and unmanaged bank
usage of every version, with per-group IDs, order, picks, points, quiz links, and
publication state. `older_banks` and `unmanaged_banks` remain convenience subsets.
`unlisted_references` records group links outside the course inventory. The
report also includes a timestamp, course/target version, scope, errors, and a
`complete` flag. Treat this as a schema change when consuming previous exports.

Permission/network failures are explicit. Group failures do not prevent scanning
other quizzes, and later quiz-page failures preserve earlier results. Counts on
an incomplete report are observations, not exhaustive totals; roll-forward
availability also remains uncertain when unknown uses could exceed capacity.
Incomplete scans exit with code 1 after writing available JSON results. Completed
audits exit with code 0, regardless of findings.

## Roll forward an unpublished quiz

Prepare the new-version banks first using `quizgen banks --yaml ...`. Roll-forward
only uses existing, verified replacements; it does not generate missing banks.
Start with a single unpublished quiz in test Canvas:

```sh
quizgen banks --roll-forward --course-id 33852 --quiz-id 161452 --dry-run
```

Omit `--dry-run` to review the concrete plan and receive **one confirmation for
the entire eligible batch**:

```sh
quizgen banks --roll-forward --course-id 33852 --quiz-id 161452 \
  --json-output out/roll-forward.json
```

Use an actual unpublished quiz ID. Add `--prod` for production Canvas. Repeat
`--quiz-id` to select several quizzes; omit it to plan all eligible unpublished
quizzes in the course. `--dry-run` never writes to Canvas and does not prompt.
There is no per-bank confirmation or automatic approval flag. `--roll-forward`
is a separate `banks` mode; it cannot be combined with `--yaml`, `--audit`, or
`--status`, and is not yet an option on `generate`.

The plan lists old/new bank names and IDs, quiz/group IDs, pick counts, points,
and skip reasons. It is constructed after one course audit, with additional
read-only checks on eligible quizzes before approval. Incomplete audits block
updates. Published quizzes, unknown publication states, student attempts,
unverified source links, missing/ambiguous/undersized replacements, stale group
metadata, and bank groups containing embedded questions are excluded. Preview
submissions are allowed. A known active source bank with too few questions can
be replaced when its new-version bank is sufficient. Unlisted/deleted sources
without a verified identity are not repaired by guessing a replacement.

After the batch confirmation, each quiz is revalidated against the reviewed
snapshot. Replacement bank metadata/capacity and unpublished/submission state
are checked again. Canvas's group update endpoint does not accept a new bank ID,
so the operation:

1. Creates replacement groups with the original name, pick count, and points.
2. Reorders the complete quiz, including standalone questions, to stage each
   replacement immediately before its original.
3. Reads back and verifies replacement metadata and staged order, retaining all
   originals until verification succeeds.
4. Deletes the original groups, applies the final order, and verifies group
   references, question membership, question count, points, and quiz settings.

Groups receive new IDs. Quizzes stay unpublished; banks are never deleted or
modified. Other inline groups and standalone questions retain their order and
membership. Preserving full root order requires reading the selected quizzes'
question metadata in addition to the lightweight audit. No quiz notifications
or publishing settings are explicitly changed by this operation.

The default recovery journal is
`out/bank-roll-forward-TIMESTAMP.json`; `--json-output` selects its path instead.
It records the reviewed plan/snapshots, last requested operation phase, old/new group
IDs, verified deletions, and per-quiz results. The journal is written before
Canvas mutations and after each phase. With `--dry-run`, optional JSON output
contains the plan only. Declining the batch prompt makes no Canvas changes.

The batch stops on the first execution failure. Before deletion begins, known
staged groups are removed and the original state is verified when possible.
After deletion has been attempted, verified replacements are retained and the
result is marked `manual_review_required`; an uncertain create response also
requires review because the server may have created a group without returning
its ID. Earlier completed quizzes remain updated. Failed batches exit with
code 1. Unfinished journals are protected from being overwritten; select a new
output path after review. Inspect the journal and quiz before retrying; automatic resume or
rollback after original deletion is not implemented.

Canvas provides no transaction or quiz edit lock for these calls. Temporary
additional groups exist during staging, so do not edit or publish affected
quizzes while the command runs. The tool rechecks publication/submission state
throughout, but cannot eliminate concurrent changes between requests. Validate
the workflow on one unpublished test quiz before using a larger batch.

Run the bank and QTI regression checks with:

```sh
python -m pytest tests/test_bank_roll_forward.py tests/test_bank_audit.py tests/test_question_banks.py tests/test_qti_export.py tests/test_canvas_ordering.py tests/test_canvas_payloads.py
```
