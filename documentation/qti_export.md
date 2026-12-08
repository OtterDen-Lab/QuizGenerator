# Experimental Canvas QTI export

Use `quizgen generate --yaml quiz.yaml --qti-variations N` to write a Canvas Classic Quiz QTI 1.2 ZIP in `out/`. Canvas uses a QTI 1.2 dialect for imports; generic QTI 2.1 choice interactions are otherwise imported as Multiple Answers.

The prototype supports multiple-choice, dropdown, fill-in-the-blank, and matching interactions. Fill-in-the-blank and dropdown questions use Canvas's bracket placeholders and `response_lid` answer mappings. It rejects essays and mixed interactions before producing a package.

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
