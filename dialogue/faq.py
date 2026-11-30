"""Offline TF-IDF retrieval over the FAQ questions."""
import csv
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DEFAULT_FAQ = Path(__file__).resolve().parents[1] / "data" / "faq" / "QA.csv"
DEFAULT_DICTIONARY = DEFAULT_FAQ.with_name("domain_terms.csv")
_TOKEN_RUN = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


@dataclass(frozen=True)
class FaqEntry:
    id: str
    question: str
    answer: str
    source: str
    source_url: str
    scope: str
    verified_on: str
    required_terms: str
    excluded_terms: str = ""


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip()


def _term_counts(text: str) -> Counter:
    """Use Chinese characters and bigrams, and keep ASCII words intact."""
    terms = Counter()
    for token in _TOKEN_RUN.findall(text):
        if token.isascii():
            terms[token] += 1
        else:
            terms.update(token)
            terms.update(token[index:index + 2] for index in range(len(token) - 1))
    return terms


class FaqIndex:
    def __init__(self, path: Path = DEFAULT_FAQ, *, dictionary_path: Path | None = DEFAULT_DICTIONARY):
        with Path(path).open(encoding="utf-8-sig", newline="") as file:
            self.entries = [FaqEntry(**row) for row in csv.DictReader(file)]
        if not self.entries:
            raise ValueError(f"FAQ is empty: {path}")

        self.aliases = {}
        if dictionary_path is not None:
            with Path(dictionary_path).open(encoding="utf-8-sig", newline="") as file:
                for row in csv.DictReader(file):
                    alias = _normalize(row["alias"])
                    canonical = _normalize(row["canonical"])
                    if not alias or not canonical or alias in self.aliases:
                        raise ValueError(f"invalid or duplicate domain alias: {alias!r}")
                    self.aliases[alias] = canonical
        alternatives = []
        for alias in sorted(self.aliases, key=len, reverse=True):
            literal = re.escape(alias)
            if alias.isascii():
                literal = rf"(?<![a-z0-9]){literal}(?![a-z0-9])"
            alternatives.append(literal)
        self.alias_pattern = re.compile("|".join(alternatives)) if alternatives else None

        self.required_terms = [
            [self._parse_terms(group) for group in entry.required_terms.split(";") if group.strip()]
            for entry in self.entries
        ]
        self.excluded_terms = [self._parse_terms(entry.excluded_terms) for entry in self.entries]
        questions = [_term_counts(self._canonicalize(entry.question)) for entry in self.entries]
        document_frequency = Counter()
        for question in questions:
            document_frequency.update(question.keys())
        self.idf = {
            term: math.log((1 + len(questions)) / (1 + frequency)) + 1
            for term, frequency in document_frequency.items()
        }
        self.vectors = [self._vector(question) for question in questions]

    def _parse_terms(self, terms: str) -> tuple[str, ...]:
        return tuple(self._canonicalize(term) for term in terms.split("|") if term.strip())

    def _canonicalize(self, text: str) -> str:
        text = _normalize(text)
        if self.alias_pattern is not None:
            return self.alias_pattern.sub(lambda match: self.aliases[match[0]], text)
        return text

    def _vector(self, counts: Counter) -> dict[str, float]:
        weights = {
            term: frequency * self.idf[term]
            for term, frequency in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        return {term: weight / norm for term, weight in weights.items()}

    def match(self, text: str) -> tuple[FaqEntry | None, float]:
        text = self._canonicalize(text)
        eligible = [
            (entry, question)
            for entry, question, required, excluded in zip(
                self.entries, self.vectors, self.required_terms, self.excluded_terms,
            )
            if all(any(term in text for term in group) for group in required)
            and not any(term in text for term in excluded)
        ]
        if not eligible:
            return None, 0.0
        # Apply scope rules first. Household vocabulary in a rail question
        # must not inflate the query norm and cause unrelated rejections.
        vocabulary = set().union(*(question.keys() for _, question in eligible))
        query = self._vector(Counter({term: count for term, count in _term_counts(text).items()
                                      if term in vocabulary}))
        weighted_matches = [
            (
                sum(weight * question.get(term, 0.0) for term, weight in query.items()),
                entry,
            )
            for entry, question in eligible
        ]
        weighted_matches.sort(key=lambda match: match[0], reverse=True)
        score, entry = weighted_matches[0]
        runner_up = weighted_matches[1][0] if len(weighted_matches) > 1 else 0.0
        if score < 0.27 or score - runner_up < 0.035:
            return None, score
        return entry, score
