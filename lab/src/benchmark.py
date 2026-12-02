from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Deterministic offline quality heuristic in [0.0, 5.0].

    Formula:
    - Coverage (0..3.5): 3.5 * (matched_expected / len(expected)), or 2.5 when expected is empty
    - Non-refusal (0..1.0): 0.0 if answer indicates missing info ("chưa có thông tin",
      "chưa thấy thông tin", "không biết", "chưa biết"), else 1.0
    - Concise length (0..0.5): 0.5 if 10 <= len(text) <= 400 else 0.25 (0 if empty)
    """

    stripped = unicodedata.normalize("NFC", answer or "").strip()
    if not stripped:
        return 0.0

    norm_answer = stripped.casefold()
    if expected:
        hits = sum(1 for item in expected if _norm(item) in norm_answer)
        coverage = 3.5 * (hits / len(expected))
    else:
        coverage = 2.5

    refusal_markers = ("chưa có thông tin", "chưa thấy thông tin", "không biết", "chưa biết")
    informativeness = 0.0 if any(marker in norm_answer for marker in refusal_markers) else 1.0
    conciseness = 0.5 if 10 <= len(stripped) <= 400 else 0.25

    score = min(5.0, max(0.0, coverage + informativeness + conciseness))
    return round(score, 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over conversations using fresh recall threads."""

    del config
    seen_threads: list[str] = []
    seen_users: list[str] = []
    for conv in conversations:
        uid = conv["user_id"]
        if uid not in seen_users:
            seen_users.append(uid)

    initial_memory = {uid: agent.memory_file_size(uid) for uid in seen_users}
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        conv_id = conv["id"]
        user_id = conv["user_id"]
        train_thread = f"{conv_id}-train"
        seen_threads.append(train_thread)

        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        for idx, question_spec in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{idx}"
            seen_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, question_spec["question"])
            answer = str(result.get("response", ""))
            expected = list(question_spec.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in seen_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in seen_threads)
    compactions = sum(agent.compaction_count(tid) for tid in seen_threads)
    memory_growth_bytes = sum(agent.memory_file_size(uid) - initial_memory[uid] for uid in seen_users)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown table with the 6 required metrics."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    data_rows = [
        [
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        ]
        for row in rows
    ]
    widths = [max(len(headers[i]), *(len(r[i]) for r in data_rows)) for i in range(len(headers))]

    def fmt_line(cells: list[str]) -> str:
        return "| " + " | ".join(cells[i].ljust(widths[i]) for i in range(len(headers))) + " |"

    sep = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    lines = [fmt_line(headers), sep, *(fmt_line(r) for r in data_rows)]
    return "\n".join(lines)


def _run_suite(suite_title: str, dataset_path: Path, base_config) -> None:
    conversations = load_conversations(dataset_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        baseline_dir = tmp_root / "baseline_state"
        advanced_dir = tmp_root / "advanced_state"
        baseline_dir.mkdir(parents=True, exist_ok=True)
        advanced_dir.mkdir(parents=True, exist_ok=True)

        baseline_cfg = replace(base_config, state_dir=baseline_dir, live_mode=False)
        advanced_cfg = replace(base_config, state_dir=advanced_dir, live_mode=False)

        baseline = BaselineAgent(baseline_cfg, force_offline=True)
        advanced = AdvancedAgent(advanced_cfg, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, baseline_cfg),
            run_agent_benchmark("Advanced", advanced, conversations, advanced_cfg),
        ]
    print(f"### {suite_title}")
    print(format_rows(rows))
    print()


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites offline."""

    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as tmp:
        prev_state_dir = os.environ.get("LAB_STATE_DIR")
        os.environ["LAB_STATE_DIR"] = tmp
        try:
            config = load_config(root)
        finally:
            if prev_state_dir is None:
                os.environ.pop("LAB_STATE_DIR", None)
            else:
                os.environ["LAB_STATE_DIR"] = prev_state_dir
        _run_suite(
            "Standard Benchmark (10 conversations, 101 turns, 14 recall questions)",
            config.data_dir / "conversations.json",
            config,
        )
        _run_suite(
            "Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)",
            config.data_dir / "advanced_long_context.json",
            config,
        )


if __name__ == "__main__":
    main()
