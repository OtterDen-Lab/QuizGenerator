"""Run with: .venv/bin/python -m pytest tests/test_language_questions.py."""
import random

import pytest

from QuizGenerator.generation.premade_questions.cst334.languages import (
  BNF,
  ValidStringsInLanguageQuestion,
)


@pytest.mark.parametrize(('grammar', 'spaced', 'valid', 'invalid'), [
  ('<A> ::= a <B> a |\n<B> ::= b <C> b |\n<C> ::= c <A> c |', False,
   ['', 'aa', 'abba', 'abccba', 'abcaacba'], ['ac', 'abc', '<A>', 'aabb']),
  ('<E> ::= <E> + <N> | <N>\n<N> ::= 0 | 1', False,
   ['0', '1+0', '0+1+0'], ['', '0+', '<E>+0']),
  ('<S> ::= <A> <B>\n<A> ::= | <A> a\n<B> ::= | b', False,
   ['', 'a', 'b', 'aab'], ['ba', 'bb']),
  ('<S> ::= The cat | <S> and <S>', True,
   ['The cat', 'The cat and The cat'], ['', 'Thecat', 'The dog']),
])
def test_grammar_membership(grammar, spaced, valid, invalid):
  parsed = BNF.parse_bnf(grammar, random.Random(0))
  for value in valid:
    assert parsed.accepts(value, spaced), value
  for value in invalid:
    assert not parsed.accepts(value, spaced), value


def test_canvas_choices_deduplicate_empty_strings_and_grade_overlap():
  # Both generators and an early-stopped derivation can produce valid strings.
  context = ValidStringsInLanguageQuestion._build_context(
    rng_seed=4,
    grammar_str_good='<S> ::= | a | b',
    grammar_str_bad='<S> ::= | a | x',
  )
  _, answers = ValidStringsInLanguageQuestion._build_body(context)
  payload = [entry for answer in answers for entry in answer.get_for_canvas()]
  texts = [entry['answer_text'] for entry in payload]
  assert len(texts) == len(set(texts))
  assert texts.count('""') == 1
  assert '' not in texts
  weights = {entry['answer_text']: entry['answer_weight'] for entry in payload}
  assert weights == {'""': 100, 'a': 100, 'b': 100, 'x': 0, '<S>': 0}


@pytest.mark.parametrize('seed', range(40))
def test_default_choices_are_unique_and_graded_by_membership(seed):
  context = ValidStringsInLanguageQuestion._build_context(rng_seed=seed)
  answers = context['answer_options']
  assert len({answer.value for answer in answers}) == len(answers)
  assert any(answer.correct for answer in answers)
  for answer in answers:
    value = '' if answer.value == '""' else answer.value
    assert answer.correct == context['grammar_good'].accepts(value, context['include_spaces'])
