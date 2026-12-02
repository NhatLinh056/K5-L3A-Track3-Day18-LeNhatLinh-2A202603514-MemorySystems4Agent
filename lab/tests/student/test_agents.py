from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def make_config(tmp_path: Path):
    """Build an isolated offline config pointing `state_dir` into `tmp_path`."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited once, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    path = store.write_text("alice", "Nơi ở: Đà Nẵng\nGhi chú: Đà Nẵng rất đẹp.")
    store.write_text("bob", "Nơi ở: Hà Nội")

    assert path == store.path_for("alice")
    assert store.edit_text("alice", "Đà Nẵng", "Huế") is True
    updated = store.read_text("alice")
    assert updated == "Nơi ở: Huế\nGhi chú: Đà Nẵng rất đẹp."
    assert store.edit_text("alice", "không có chuỗi này", "x") is False
    assert store.read_text("bob") == "Nơi ở: Hà Nội"
    assert store.file_size("alice") == len(updated.encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and early facts."""

    del tmp_path
    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    manager.append("thread-a", "user", "Mình tên là Minh Thư.")
    for i in range(10):
        manager.append(
            "thread-a",
            "user",
            f"Tin tức kỹ thuật dài dòng số {i}: " + ("chi tiết kiến trúc hệ thống agent " * 6),
        )

    ctx = manager.context("thread-a")
    assert manager.compaction_count("thread-a") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread-a")
    assert len(ctx["messages"]) == 2
    assert "số 8" in ctx["messages"][0]["content"]
    assert "số 9" in ctx["messages"][1]["content"]
    assert "minh thư" in unicodedata.normalize("NFC", ctx["summary"]).casefold()
    assert manager.compaction_count("thread-b") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced remembers across instances/threads with correction & noise rejection, while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    baseline.reply("u1", "t1", "Mình tên là Bảo Ngọc. Mình ở Cần Thơ.")
    assert "bảo ngọc" in baseline.reply("u1", "t1", "Mình tên gì?")["response"].casefold()
    assert "bảo ngọc" not in baseline.reply("u1", "t2", "Mình tên gì?")["response"].casefold()
    assert baseline.memory_file_size("u1") == 0

    advanced.reply("u1", "t1", "Mình tên là Bảo Ngọc. Mình ở Cần Thơ. Mình làm data engineer.")
    advanced.reply("u1", "t2", "Mình không còn ở Cần Thơ, giờ chuyển sang sống ở Quy Nhơn.")
    advanced.reply("u1", "t2", "Hà Nội chỉ là nơi đi họp, mình không sống ở đó.")
    advanced.reply("u1", "t2", "Product manager chỉ là câu đùa, nghề của mình vẫn là data engineer.")
    advanced.reply("u1", "t2", "Mình có sống ở Cần Thơ không?")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = restarted.reply("u1", "t3-fresh", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"].casefold()
    assert "bảo ngọc" in ans
    assert "quy nhơn" in ans
    assert "data engineer" in ans
    assert "cần thơ" not in ans
    assert "hà nội" not in ans
    assert "product manager" not in ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        turn = f"Lượt {idx}: " + ("nội dung phân tích hệ thống phân tán và memory compaction " * 6)
        baseline.reply("stress-user", "long-thread", turn)
        advanced.reply("stress-user", "long-thread", turn)

    assert advanced.compaction_count("long-thread") > 0
    assert baseline.compaction_count("long-thread") == 0
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")


def test_extraction_unseen_user_and_question_guard(tmp_path: Path) -> None:
    """Verify extraction handles unseen names/cities and ignores recall prompts."""

    del tmp_path
    assert extract_profile_updates("Nhắc lại giúp mình tên và nơi ở hiện tại.") == {}
    assert extract_profile_updates("Bạn thử nhớ lại xem đồ uống yêu thích của mình là gì.") == {}
    facts = extract_profile_updates("Mình tên là Hải Đăng, đang sống ở Hải Phòng và làm AI researcher.")
    assert facts.get("name") == "Hải Đăng"
    assert facts.get("location") == "Hải Phòng"
    assert facts.get("profession") == "AI researcher"
    assert estimate_tokens("") == 0 and estimate_tokens("Hải Phòng") > 0
