"""Guards against overfitting to the data: fails if source code names a dataset record,
copies text from the worked sample answers, or lets the agent read the worked answers.

Scanned: every .py and .md file under code/, except generated outputs (runs, traces, cache,
and the evaluator's per-case reports, which must list case IDs by design)."""
from __future__ import annotations

import csv
import json
import re
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
DATA = CODE_DIR.parent / "dataset"

PREFIXES = ["case", "campaign", "scope", "ad", "delivery", "outcome-report", "secondary-report", "ad-limit",
            "ab-test", "arm", "video-segment"]
ID_RE = re.compile(r"\b(" + "|".join(map(re.escape, PREFIXES)) + r")_[0-9]+\b")
GENERATED = {"evaluation/evaluation.md", "evaluation/usage_report.md", "evaluation/model_comparison.md"}
SKIP_DIRS = {"runs", "traces", "cache", "__pycache__"}


def source_files():
    for p in sorted(CODE_DIR.rglob("*")):
        rel = p.relative_to(CODE_DIR)
        if not p.is_file() or p.suffix not in (".py", ".md") or set(rel.parts) & SKIP_DIRS:
            continue
        if rel.as_posix() in GENERATED:
            continue
        yield rel, p.read_text(encoding="utf-8")


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def answer_sentences(min_len: int = 30) -> set[str]:
    """Sentences from the worked plans' free-text fields."""
    out = set()
    for row in csv.DictReader(open(DATA / "sample_output.csv", encoding="utf-8")):
        texts = [row["rationale"]]
        for col in ("creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
            for item in json.loads(row[col]):
                for k in ("proposed_change", "reason", "finding", "decision_rule", "detail"):
                    if isinstance(item.get(k), str):
                        texts.append(item[k])
        for t in texts:
            for sent in re.split(r"(?<=[.!?])\s+", t):
                if len(sent) >= min_len:
                    out.add(_norm(sent))
    return out


class NoAnswersInCode(unittest.TestCase):
    def test_no_dataset_ids_in_source(self):
        hits = [f"{rel}:{i + 1}: {m.group(0)}" for rel, text in source_files()
                for i, line in enumerate(text.splitlines()) for m in ID_RE.finditer(line)]
        self.assertEqual(hits, [], "source code names dataset records:\n" + "\n".join(hits[:20]))

    def test_no_worked_answer_text_in_source(self):
        sentences = answer_sentences()
        self.assertGreater(len(sentences), 100)
        hits = []
        for rel, text in source_files():
            t = _norm(text)
            hits += [f"{rel}: {s[:80]}" for s in sentences if s in t]
        self.assertEqual(hits, [], "source code contains worked-answer text:\n" + "\n".join(hits[:20]))

    def test_agent_never_reads_worked_answers(self):
        agent_files = [(rel, text) for rel, text in source_files()
                       if rel.parts[0] == "agent" or rel.as_posix() == "main.py"]
        self.assertTrue(agent_files)
        hits = [str(rel) for rel, text in agent_files if "sample_output" in text]
        self.assertEqual(hits, [], "agent code refers to the worked answers")

    def test_scanner_detects_ids(self):   # the guard itself works
        self.assertTrue(ID_RE.search("fund " + "scope" + "_12 now"))
        self.assertFalse(ID_RE.search("written <scope_id>/<ad_id>"))


if __name__ == "__main__":
    unittest.main()
