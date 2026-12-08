#!/usr/bin/env python
from __future__ import annotations

import abc
import enum
import html
import logging
import random

import QuizGenerator.generation.contentast as ca
from QuizGenerator.generation.question import Question, QuestionRegistry

log = logging.getLogger(__name__)


class LanguageQuestion(Question, abc.ABC):
  def __init__(self, *args, **kwargs):
    kwargs["topic"] = kwargs.get("topic", Question.Topic.LANGUAGES)
    super().__init__(*args, **kwargs)


class StandaloneLanguageChoices(ca.Container):
  def __init__(self, answer_options: list[ca.Answer]):
    super().__init__([])
    self.answer_options = list(answer_options)

  def render_markdown(self, **kwargs):
    return ""

  def render_html(self, **kwargs):
    return ""

  def render_latex(self, **kwargs):
    return ""

  def render_typst(self, **kwargs):
    return ""

  def render_standalone_html(self, **kwargs):
    option_html: list[str] = []
    for answer in self.answer_options:
      display = answer.get_display_string() if hasattr(answer, "get_display_string") else str(answer)
      display = display if display != "" else '""'
      option_html.append(
        f'<label class="quizgen-checkbox-option" data-correct="{str(bool(getattr(answer, "correct", False))).lower()}">'
        '<input type="checkbox" class="quizgen-checkbox-input">'
        f'<span class="quizgen-choice-text"><code>{html.escape(display)}</code></span>'
        '<span class="quizgen-feedback" aria-live="polite"></span>'
        '</label>'
      )
    return f'<div class="quizgen-checkbox-list">{"".join(option_html)}</div>'

class BNF:
  
  class Grammar:
    def __init__(self, symbols, start_symbol=None):
      self.start_symbol = start_symbol if start_symbol is not None else symbols[0]
      self.symbols = symbols
  
    def generate(self, include_spaces=False, early_exit=False, early_exit_min_iterations=5):
      curr_symbols : list[BNF.Symbol] = [self.start_symbol]
      prev_symbols: list[BNF.Symbol] = curr_symbols
      
      iteration_count = 0
      # Check to see if we have any non-terminals left
      while any(map(lambda s: s.kind == BNF.Symbol.Kind.NonTerminal, curr_symbols)):
        # Grab the previous symbols in case we are early exitting
        prev_symbols = curr_symbols
        
        # Walk through the current symbols and build a new list of symbols from it
        next_symbols : list[BNF.Symbol] = []
        for symbol in curr_symbols:
          next_symbols.extend(symbol.expand())
        curr_symbols = next_symbols
        
        iteration_count += 1
        
        if early_exit and iteration_count > early_exit_min_iterations:
          break
        
      if early_exit:
        # If we are doing an early exit then we are going to return things with non-terminals
        curr_symbols = prev_symbols
      
      # Take all the current symbols and combine them
      return ('' if not include_spaces else ' ').join([str(s) for s in curr_symbols])
    
    def accepts(self, value: str, include_spaces=False) -> bool:
      """Recognize a complete string, including recursive and empty productions.

      Earley states track (left side, production, position, origin). Terminals
      are words for spaced output and characters for concatenated output.
      """
      tokens = value.split(" ") if include_spaces and value else list(value)
      rules = {}
      for symbol in self.symbols:
        rules[symbol] = [
          tuple(
            token
            for part in production.production
            for token in (
              [part] if part.kind == BNF.Symbol.Kind.NonTerminal
              else [str(part)] if include_spaces else list(str(part))
            )
          )
          for production in symbol.productions
        ]
      start = (None, (self.start_symbol,), 0, 0)
      chart = [set() for _ in range(len(tokens) + 1)]
      chart[0].add(start)
      for index in range(len(chart)):
        # Iterate to closure so nullable rules work regardless of state order.
        changed = True
        while changed:
          before = len(chart[index])
          for lhs, rhs, dot, origin in list(chart[index]):
            if dot == len(rhs):
              for parent, parts, offset, begin in list(chart[origin]):
                if offset < len(parts) and parts[offset] is lhs:
                  chart[index].add((parent, parts, offset + 1, begin))
            elif isinstance(rhs[dot], BNF.Symbol):
              for production in rules[rhs[dot]]:
                chart[index].add((rhs[dot], production, 0, index))
            elif index < len(tokens) and rhs[dot] == tokens[index]:
              chart[index + 1].add((lhs, rhs, dot + 1, origin))
          changed = len(chart[index]) != before
      return (None, (self.start_symbol,), 1, 0) in chart[-1]

    def print(self):
      for symbol in self.symbols:
        print(symbol.get_full_str())
        
    def get_grammar_string(self):
      lines = []
      for symbol in self.symbols:
        lines.append(f"{symbol.get_full_str()}")

      return '\n'.join(lines)
      
  class Symbol:
    
    class Kind(enum.Enum):
      NonTerminal = enum.auto()
      Terminal = enum.auto()
      
    def __init__(self, symbol : str, kind : Kind, rng):
      self.symbol = symbol
      self.kind = kind
      self.productions : list[BNF.Production] = [] # productions
      self.rng = rng
    
    def __str__(self):
      # if self.kind == BNF.Symbol.Kind.NonTerminal:
      #   return f"`{self.symbol}`"
      # else:
      #   return f"{self.symbol}"
      return f"{self.symbol}"
    
    def get_full_str(self):
      return f"{self.symbol} ::= {' | '.join([str(p) for p in self.productions])}"
    
    def add_production(self, production: BNF.Production):
      self.productions.append(production)
    
    def expand(self) -> list[BNF.Symbol]:
      if self.kind == BNF.Symbol.Kind.Terminal:
        return [self]
      return self.rng.choice(self.productions).production
  
  class Production:
    def __init__(self, production_line, nonterminal_symbols: dict[str, BNF.Symbol], rng):
      if len(production_line.strip()) == 0:
        self.production = []
      else:
        self.production = [
          (nonterminal_symbols.get(symbol, BNF.Symbol(symbol, BNF.Symbol.Kind.Terminal, rng=rng)))
          for symbol in production_line.split()
        ]
      
    def __str__(self):
      if len(self.production) == 0:
        return '""'
      return f"{' '.join([str(s) for s in self.production])}"
  
  
  @staticmethod
  def parse_bnf(grammar_str, rng) -> BNF.Grammar:
    
    # Figure out all the nonterminals and create a Token for them
    terminal_symbols = {}
    start_symbol = None
    for line in grammar_str.strip().splitlines():
      if "::=" in line:
        non_terminal_str, _ = line.split("::=", 1)
        non_terminal_str = non_terminal_str.strip()
        
        terminal_symbols[non_terminal_str] = BNF.Symbol(non_terminal_str, BNF.Symbol.Kind.NonTerminal, rng=rng)
        if start_symbol is None:
          start_symbol = terminal_symbols[non_terminal_str]
    
    # Parse the grammar statement
    for line in grammar_str.strip().splitlines():
      if "::=" in line:
        # Split the line into non-terminal and its expansions
        non_terminal_str, expansions = line.split("::=", 1)
        non_terminal_str = non_terminal_str.strip()
        
        non_terminal = terminal_symbols[non_terminal_str]
        
        for production_str in expansions.split('|'):
          production_str = production_str.strip()
          non_terminal.add_production(BNF.Production(production_str, terminal_symbols, rng=rng))
    bnf_grammar = BNF.Grammar(list(terminal_symbols.values()), start_symbol)
    return bnf_grammar


@QuestionRegistry.register("LanguageQuestion")
class ValidStringsInLanguageQuestion(LanguageQuestion):
  MAX_TRIES = 1000
  EMPTY_STRING_DISPLAY = "\"\""

  @classmethod
  def _canonicalize_generated_string(cls, value: str) -> str:
    return cls.EMPTY_STRING_DISPLAY if value == "" else value
  
  def __init__(self, grammar_str_good: str | None = None, grammar_str_bad: str | None = None, *args, **kwargs):
    # Preserve question-specific params for QR code config
    if grammar_str_good is not None:
      kwargs['grammar_str_good'] = grammar_str_good
    if grammar_str_bad is not None:
      kwargs['grammar_str_bad'] = grammar_str_bad

    super().__init__(*args, **kwargs)
    self.answer_kind = ca.Answer.CanvasAnswerKind.MULTIPLE_ANSWER

  @classmethod
  def _select_random_grammar(cls, rng):
    """Select and return a random grammar configuration."""
    which_grammar = rng.choice(range(4))

    if which_grammar == 0:
      # todo: make a few different kinds of grammars that could be picked
      grammar_str_good = """
        <expression> ::= <term> | <expression> + <term> | <expression> - <term>
        <term>       ::= <factor> | <term> * <factor> | <term> / <factor>
        <factor>     ::= <number>
        <number>     ::= <digit> | <number> <digit>
        <digit>      ::= 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9
      """
      # Adding in a plus to number
      grammar_str_bad = """
        <expression> ::= <term> | <expression> + <term> | <expression> - <term>
        <term>       ::= <factor> | <term> * <factor> | <term> / <factor>
        <factor>     ::= <number>
        <number>     ::= <digit> + | <digit> <number>
        <digit>      ::= 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9
      """
      include_spaces = False
      max_length = 30
    elif which_grammar == 1:
      grammar_str_good = """
        <sentence> ::= <subject> <verb> <object>
        <subject> ::= The cat | A dog | The bird | A child | <adjective> <animal>
        <animal> ::= cat | dog | bird | child
        <adjective> ::= happy | sad | angry | playful
        <verb> ::= chases | sees | hates | loves
        <object> ::= the ball | the toy | the tree | <adjective> <object>
      """
      grammar_str_bad = """
        <sentence> ::= <subject> <verb> <object>
        <subject> ::= The human | The dog | A bird | Some child | A <adjective> <animal>
        <animal> ::= cat | dog | bird | child
        <adjective> ::= happy | sad | angry | playful
        <verb> ::= chases | sees | hates | loves
        <object> ::= the ball | the toy | the tree | <adjective> <object>
      """
      include_spaces = True
      max_length = 100
    elif which_grammar == 2:
      grammar_str_good = """
        <poem> ::= <line> | <line> <poem>
        <line> ::= <subject> <verb> <object> <modifier>
        <subject> ::= whispers | shadows | dreams | echoes | <compound-subject>
        <compound-subject> ::= <subject> and <subject>
        <verb> ::= dance | dissolve | shimmer | collapse | <compound-verb>
        <compound-verb> ::= <verb> then <verb>
        <object> ::= beneath | between | inside | around | <compound-object>
        <compound-object> ::= <object> through <object>
        <modifier> ::= silently | violently | mysteriously | endlessly | <recursive-modifier>
        <recursive-modifier> ::= <modifier> and <modifier>
      """
      grammar_str_bad = """
        <bad-poem> ::= <almost-valid-line> | <bad-poem> <bad-poem>
        <almost-valid-line> ::= <tricky-subject> <tricky-verb> <tricky-object> <tricky-modifier>
        <tricky-subject> ::= whispers | shadows and and | <duplicate-subject>
        <duplicate-subject> ::= whispers whispers
        <tricky-verb> ::= dance | <incorrect-verb-placement> | <verb-verb>
        <incorrect-verb-placement> ::= dance dance
        <verb-verb> ::= dance whispers
        <tricky-object> ::= beneath | <object-verb-swap> | <duplicate-object>
        <object-verb-swap> ::= dance beneath
        <duplicate-object> ::= beneath beneath
        <tricky-modifier> ::= silently | <modifier-subject-swap> | <duplicate-modifier>
        <modifier-subject-swap> ::= whispers silently
        <duplicate-modifier> ::= silently silently
      """
      include_spaces = True
      max_length = 100
    elif which_grammar == 3:
      grammar_str_good = """
        <A> ::= a <B> a |
        <B> ::= b <C> b |
        <C> ::= c <A> c |
      """
      grammar_str_bad = """
        <A> ::= a <B> c
        <B> ::= b <C> a |
        <C> ::= c <A> b |
      """
      include_spaces = False
      max_length = 100

    return {
      "grammar_str_good": grammar_str_good,
      "grammar_str_bad": grammar_str_bad,
      "include_spaces": include_spaces,
      "max_length": max_length,
    }
  
  @classmethod
  def _build_context(cls, *, rng_seed=None, **kwargs):
    rng = random.Random(rng_seed)

    grammar_str_good = kwargs.get("grammar_str_good")
    grammar_str_bad = kwargs.get("grammar_str_bad")

    if grammar_str_good is not None and grammar_str_bad is not None:
      include_spaces = kwargs.get("include_spaces", False)
      max_length = kwargs.get("max_length", 30)
    else:
      selection = cls._select_random_grammar(rng)
      grammar_str_good = selection["grammar_str_good"]
      grammar_str_bad = selection["grammar_str_bad"]
      include_spaces = selection["include_spaces"]
      max_length = selection["max_length"]

    grammar_good = BNF.parse_bnf(grammar_str_good, rng)
    grammar_bad = BNF.parse_bnf(grammar_str_bad, rng)

    num_answer_options = kwargs.get("num_answer_options", 4)
    num_answer_blanks = kwargs.get("num_answer_blanks", 4)

    answer_options = []

    answer_text_set = set()

    def add_option(value):
      display = cls._canonicalize_generated_string(value)
      if len(value) >= max_length or display in answer_text_set:
        return
      answer_text_set.add(display)
      answer_options.append(ca.Answer(
        value=display,
        kind=ca.Answer.CanvasAnswerKind.MULTIPLE_ANSWER,
        correct=grammar_good.accepts(value, include_spaces),
      ))

    add_option(grammar_good.generate(include_spaces))
    add_option(grammar_bad.generate(include_spaces))
    add_option(grammar_bad.generate(include_spaces, early_exit=True))

    num_tries = 0
    while len(answer_options) < 10 and num_tries < cls.MAX_TRIES:
      correct = rng.choice([True, False])
      early_exit = rng.choice([True, False]) if not correct else False
      grammar = grammar_good if correct or early_exit else grammar_bad
      add_option(grammar.generate(include_spaces, early_exit=early_exit))
      num_tries += 1

    featured_answers = {
      cls._canonicalize_generated_string(grammar_good.generate(include_spaces)),
      cls._canonicalize_generated_string(grammar_bad.generate(include_spaces)),
      cls._canonicalize_generated_string(grammar_good.generate(include_spaces, early_exit=True))
    }
    num_feature_tries = 0
    while len(featured_answers) < num_answer_options and num_feature_tries < cls.MAX_TRIES:
      featured_answers.add(
        rng.choice([
          lambda: cls._canonicalize_generated_string(grammar_good.generate(include_spaces)),
          lambda: cls._canonicalize_generated_string(grammar_bad.generate(include_spaces)),
          lambda: cls._canonicalize_generated_string(grammar_good.generate(include_spaces, early_exit=True)),
        ])()
      )
      num_feature_tries += 1

    if len(featured_answers) < num_answer_options:
      log.warning(
        "LanguageQuestion only found %d featured answers after %d attempts; "
        "requested %d.",
        len(featured_answers),
        num_feature_tries,
        num_answer_options,
      )

    return {
      "grammar_good": grammar_good,
      "answer_options": answer_options,
      "featured_answers": featured_answers,
      "include_spaces": include_spaces,
      "num_answer_blanks": num_answer_blanks,
    }

  @classmethod
  def _build_body(cls, context):
    """Build question body and collect answers."""
    body = ca.Section()

    body.add_element(
      ca.OnlyHtml([
        ca.Paragraph([
          "Given the following grammar, which of the below strings are part of the language?"
        ])
      ])
    )
    body.add_element(
      ca.OnlyLatex([
        ca.Paragraph([
          "Given the following grammar "
          "please circle any provided strings that are part of the language (or indicate clearly if there are none), "
          "and on each blank line provide generate a new, unique string that is part of the language."
        ])
      ])
    )

    body.add_element(
      ca.Code(context["grammar_good"].get_grammar_string())
    )

    body.add_element(
      ca.OnlyStandaloneHtml([
        StandaloneLanguageChoices(context["answer_options"]),
      ])
    )

    # Add in some answers as latex-only options to be circled
    latex_list = ca.OnlyLatex([])
    for answer in context["featured_answers"]:
      latex_list.add_element(ca.Paragraph([f"- `{str(answer)}`"]))
    body.add_element(latex_list)

    # For Latex-only, ask students to generate some more.
    body.add_element(
      ca.OnlyLatex([
        ca.AnswerBlock([ca.AnswerTypes.String("", label="") for i in range(context["num_answer_blanks"])])
      ])
    )

    return body, list(context["answer_options"])

  @classmethod
  def _build_explanation(cls, context):
    """Build question explanation."""
    explanation = ca.Section()
    explanation.add_element(
      ca.Paragraph([
        "Remember, for a string to be part of our language, we need to be able to derive it from our grammar.",
        "Unfortunately, there isn't space here to demonstrate the derivation so please work through them on your own!"
      ])
    )
    return explanation

  
