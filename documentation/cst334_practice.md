# CST334 practice quizzes

`example_files/cst334.yaml` contains 25 focused practice quizzes plus a broad
review quiz. Every currently registered CST334 question type is included.
All documents use `practice: true`, so Canvas creates ungraded practice quizzes.
Each focused quiz has five one-point questions from one setup. The broad review
has 15 one-point questions, one per question type.

| Topic | Focused practice setups |
| --- | --- |
| Bits and bytes | Default |
| Hex and binary | Default |
| Average memory access time | Default |
| Virtual address parts | Default |
| Caching | Mixed policies, FIFO, LRU, Belady/optimal |
| Base and bounds | Default |
| Segmentation | Default |
| Paging | Default |
| Hierarchical paging | Default |
| Scheduling | Mixed policies, FIFO, shortest job first, shortest time remaining, round robin |
| Multilevel feedback queue | Default MLFQ setup |
| Hard drive access time | Default |
| INode accesses | Default |
| VSFS states | `num_steps` of 3, 4, 5, and 6 |
| Language questions | Default mix of grammars |

The combined **CST334 All Questions** quiz uses mixed scheduling and caching
policies and the 3-step VSFS setup. The other questions use their class defaults.
Caching uses the default random request workload, five elements, three cache
slots, and ten requests. Scheduling uses the default three jobs. MLFQ is a
separate question type rather than a `SchedulingQuestion` policy.

## Using versioned banks

Inspect or prepare the banks without creating quizzes:

```sh
uv run quizgen banks --status --yaml example_files/cst334.yaml --course-id 33852
uv run quizgen banks --yaml example_files/cst334.yaml --bank-size 100 --course-id 33852
```

Create the practice quizzes using the banks:

```sh
uv run quizgen generate --yaml example_files/cst334.yaml \
  --num-canvas 10 --canvas-banks --bank-size 100 --course-id 33852
```

These commands target test Canvas; add `--prod` when appropriate. Generating the
file uploads all 26 quiz documents. Existing compatible banks are reused across
quizzes. Fixed policies and VSFS step counts have separate configured banks;
unspecified policies use the default banks with mixed-policy candidates. Mixed
quizzes sample policies independently and do not guarantee every policy appears
in a particular attempt. See [QTI and bank documentation](qti_export.md) for bank
naming, status, and audit behavior.

Each document uses a local YAML anchor, `&setup`, with four `*setup` references.
Editing the first question's options updates all five entries in that quiz.
Separate named entries avoid `_config.repeat`, whose nonzero seed offsets would
currently cause later repetitions to fall back to inline uploads. All five
entries can therefore reference the same class/configuration bank. Independent
Canvas selection groups may draw the same candidate more than once per attempt.

The quiz names identify each setup so students can choose a specific policy or
VSFS difficulty. `--num-canvas` is the number of candidates for any inline
fallbacks; it does not change the five questions per focused quiz or the
`--bank-size` capacity.
