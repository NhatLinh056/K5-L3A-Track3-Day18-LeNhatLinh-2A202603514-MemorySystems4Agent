from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SAFE_USER_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_QUESTION_END_RE = re.compile(
    r"(?:phải không|đúng không|là gì|ở đâu|nghề gì|tên gì|con gì|món gì|đồ uống gì|như thế nào)[.!?\s]*$",
    re.IGNORECASE,
)
_LOCATION_NOISE_RE = re.compile(
    r"(?:chỉ là nơi|không\s+(?:còn\s+|phải\s+)?(?:sống|ở)|chứ không|lúc đầu\s+mình\s+nói|trước\s+đó\s+có\s+nhắc|ví dụ cũ|đừng lấy)",
    re.IGNORECASE,
)
_PROFESSION_NOISE_RE = re.compile(
    r"(?:không còn|không phải|chỉ là câu đùa|câu đùa|đùa với|nghề cũ|đừng nói)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    stripped = normalize_text(text)
    if not stripped:
        return 0
    return (len(stripped) + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`, one isolated markdown file per user."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw or raw in {".", ".."} or any(ch in raw for ch in ("/", "\\", ":", "\x00")) or ".." in raw:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if _SAFE_USER_ID_RE.fullmatch(raw):
            folder = raw
        else:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            folder = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        profile_path = (root_resolved / folder / "User.md").resolve()
        if not profile_path.is_relative_to(root_resolved):
            raise ValueError(f"Resolved path escapes root_dir for user_id: {user_id!r}")
        return profile_path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size


def _clean_phrase(text: str) -> str:
    cleaned = normalize_text(text).strip(" .,:;\"'()-")
    return cleaned


def _split_clauses(sentence: str) -> list[str]:
    """Split a sentence into clauses around commas, semicolons, and contrast markers."""

    parts = re.split(
        r"\s*[,;:]\s*|\s+(?=nhưng\b|chứ\b|dù\b|tuy nhiên\b)",
        sentence,
        flags=re.IGNORECASE,
    )
    return [normalize_text(p) for p in parts if p and p.strip()]


def _extract_location_from_clause(clause: str) -> str | None:
    """Extract current residence location from a positive clause, skipping noise/old mentions."""

    if _LOCATION_NOISE_RE.search(clause):
        return None
    if re.search(r"\b(?:nếu|ví dụ|quán cà phê|sông|biển)\b", clause, re.IGNORECASE) and not re.search(
        r"\bnơi ở\b", clause, re.IGNORECASE
    ):
        return None

    # Handle explicit "cập nhật từ X sang Y" / "chuyển từ X sang Y"
    m_transition = re.search(
        r"(?:cập\s+nhật|chuyển|đổi)\s+từ\s+.+?\s+sang\s+(?:sống\s+(?:ở|tại)\s+|ở\s+|tại\s+)?(.+)$",
        clause,
        re.IGNORECASE,
    )
    if m_transition:
        target = m_transition.group(1)
        locs = find_known_locations(target)
        if locs:
            return locs[0][0]
        cap = re.match(r"([A-ZÀ-ỸĐ][\wÀ-ỹ.\-]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹ.\-]*){0,3})", target)
        if cap:
            return _clean_phrase(cap.group(1))

    has_residence_cue = bool(
        re.search(
            r"(?:nơi ở(?:\s+hiện\s+tại)?|sống\s+(?:ở|tại)|sinh sống\s+(?:ở|tại)|chuyển\s+(?:sang|về|tới|đến)|(?:mình|hiện(?:\s+tại)?|giờ|bây giờ|đang|vẫn)\s+(?:đang\s+)?(?:ở|tại)|làm việc\s+(?:ở|tại))",
            clause,
            re.IGNORECASE,
        )
    )
    if not has_residence_cue:
        return None

    locs = find_known_locations(clause)
    if locs:
        return locs[-1][0]

    m_cap = re.search(
        r"(?i:nơi ở(?:\s+hiện\s+tại)?(?:\s+là)?|(?:sống|làm việc|ở|tại|chuyển\s+(?:sang|về))\s+(?:ở|tại)?)\s+([^\s,.;!?]+(?:\s+[^\s,.;!?]+){0,3})",
        clause,
    )
    if m_cap:
        words = m_cap.group(1).split()
        cap_words: list[str] = []
        for w in words:
            if w and w[0].isupper():
                cap_words.append(w)
            else:
                break
        candidate = _clean_phrase(" ".join(cap_words))
        if candidate and candidate.casefold() not in {"ai", "mlops", "python"}:
            return candidate
    return None


def _extract_profession_from_clause(clause: str) -> str | None:
    """Extract current profession from a positive clause, skipping jokes/old roles."""

    if _PROFESSION_NOISE_RE.search(clause):
        return None
    if re.search(r"\b(?:nếu|ví dụ)\b", clause, re.IGNORECASE):
        return None

    patterns = (
        r"nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+vẫn)?(?:\s+là)\s+([^\n]+)",
        r"(?:^|\s)nghề\s+(?!nghiệp\b|gì\b|nào\b|cũ\b|mới\b)([^\n]+)",
        r"công\s+việc(?:\s+hiện\s+tại)?(?:\s+là)\s+([^\n]+)",
        r"(?:đang\s+làm|mình\s+làm|làm\s+nghề|và\s+làm)\s+([^\n]+)",
        r"chuyển\s+sang(?:\s+làm)?\s+([^\n]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, clause, re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        raw = re.split(
            r"\s+(?:cho|ở|tại|nên|để|vì|nhưng|chứ|nữa|nhé|và)\b",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        candidate = _clean_phrase(raw)
        low = candidate.casefold()
        if (
            not candidate
            or len(candidate) < 3
            or re.search(r"\b(?:sống|ở|tại|nhà|họp|công tác|bạn)\b", low)
            or low.startswith(("việc", "gì", "sạch", "thử", "lại", "quen", "sống", "ở ", "cũ", "mới", "hiện", "nghiệp"))
            or low in {"mình", "bạn", "đúng", "hơn", "của mình", "hiện tại", "hiện", "nghiệp"}
        ):
            continue
        return candidate
    return None


def _extract_name_from_clause(clause: str) -> str | None:
    if re.search(r"\b(?:corgi|chó|mèo|bé|con|thú cưng)\s+tên\b", clause, re.IGNORECASE):
        return None
    if re.search(r"\b(?:giúp|cho|nhớ|nhắc|hỏi)\s+mình\s+tên\b", clause, re.IGNORECASE):
        return None
    patterns = (
        r"(?:mình|tôi|em)\s+tên(?:\s+là)\s+([^\n]+)",
        r"tên\s+(?:mình|tôi|em)(?:\s+là)\s+([^\n]+)",
        r"(?:^|\s)tên(?:\s+là)?\s+([^\n]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, clause, re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        raw = re.split(r"\s+(?:chứ|nhưng|và|hiện|đang)\b", raw, maxsplit=1, flags=re.IGNORECASE)[0]
        candidate = _clean_phrase(raw)
        if not candidate or not candidate[0].isupper():
            continue
        low = candidate.casefold()
        if not re.search(r"\b(?:gì|nào|đâu|của|thích|không)\b", low) and low not in {"mình", "bạn"}:
            return candidate
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        s = normalize_text(sentence)
        if not s or s.endswith("?") or _QUESTION_END_RE.search(s):
            continue
        if is_recall_prompt(s):
            continue
        if re.match(r"^(?:bạn|mình)\s+có\b.+\bkhông$", s, re.IGNORECASE):
            continue
        if re.search(
            r"\b(?:đừng lấy|ví dụ cũ|sẽ (?:còn )?hỏi|hỏi tiếp|thông tin ổn định gồm|chuẩn bị tinh thần)\b",
            s,
            re.IGNORECASE,
        ):
            continue

        # Whole-sentence noise checks for jokes about roles
        sentence_is_joke = bool(re.search(r"\b(?:chỉ là câu đùa|câu đùa|đùa với)\b", s, re.IGNORECASE))

        for clause in _split_clauses(s):
            # 1. Name
            name = _extract_name_from_clause(clause)
            if name:
                updates["name"] = name

            # 2. Location
            loc = _extract_location_from_clause(clause)
            if loc:
                updates["location"] = loc

            # 3. Profession
            if not (sentence_is_joke and _PROFESSION_NOISE_RE.search(clause)):
                prof = _extract_profession_from_clause(clause)
                if prof:
                    updates["profession"] = prof

        # 4. Response style (sentence-level to preserve full style descriptors)
        if re.search(r"\b(?:style trả lời|trả lời|câu trả lời|giải thích)\b", s, re.IGNORECASE) and re.search(
            r"\b(?:ngắn gọn|ngắn|bullet|ví dụ|trade-off|cấu trúc|rõ ý)\b", s, re.IGNORECASE
        ):
            style_parts: list[str] = []
            for cue in (
                ("ngắn gọn", "ngắn gọn"),
                ("3 bullet", "3 bullet ngắn"),
                ("bullet", "dạng bullet ngắn"),
                ("ví dụ thực chiến", "có ví dụ thực chiến"),
                ("ví dụ thực tế", "có ví dụ thực tế"),
                ("trade-off", "ưu tiên so sánh trade-off"),
                ("cấu trúc", "có cấu trúc rõ ý"),
                ("rõ ý", "rõ ý"),
            ):
                if cue[0] in s.casefold():
                    if cue[0] == "bullet" and "3 bullet" in s.casefold():
                        continue
                    if cue[1] not in style_parts:
                        style_parts.append(cue[1])
            if style_parts:
                updates["response_style"] = ", ".join(style_parts)

        # 5. Favorite drink
        m_drink = re.search(
            r"(?:đồ uống|thức uống)\s+yêu\s+thích(?:\s+của\s+mình)?\s+là\s+([^\n,.;!?]+)",
            s,
            re.IGNORECASE,
        )
        if not m_drink:
            m_drink = re.search(
                r"(?:vẫn\s+)?uống\s+([^\n,.;!?]+?)(?:\s+như\s+cũ|\s+nhưng|\s+mỗi\s+ngày|$)",
                s,
                re.IGNORECASE,
            )
        if m_drink:
            drink = _clean_phrase(m_drink.group(1))
            if drink and not re.search(r"\b(?:gì|nào|của mình|và)\b", drink.casefold()):
                updates["favorite_drink"] = drink

        # 6. Favorite food
        m_food = re.search(
            r"(?:món\s+ăn|món)\s+yêu\s+thích(?:\s+của\s+mình)?\s+là\s+([^\n,.;!?]+)",
            s,
            re.IGNORECASE,
        )
        if not m_food:
            m_food = re.search(r"ăn\s+([^\n,.;!?]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột", s, re.IGNORECASE)
        if m_food:
            food = _clean_phrase(m_food.group(1))
            if food and not re.search(r"\b(?:gì|nào|của mình|và)\b", food.casefold()):
                updates["favorite_food"] = food

        # 7. Pet
        m_pet = re.search(
            r"(?:mình|tôi|em)\s+(?:có\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?([^\n.;!?]+)",
            s,
            re.IGNORECASE,
        )
        if not m_pet:
            m_pet = re.search(r"nhớ\s+con\s+(corgi[^\n.;!?]*?)(?:\s+vì|$)", s, re.IGNORECASE)
        if m_pet:
            pet = _clean_phrase(m_pet.group(1))
            if pet and not re.search(r"\b(?:gì|nào|của mình)\b", pet.casefold()):
                updates["pet"] = pet

        # 8. Technical / general interests
        m_int = re.search(
            r"(?:mình\s+(?:đang\s+|vẫn\s+|còn\s+)?thích|mình\s+(?:đang\s+)?quan\s+tâm(?:\s+nhiều)?\s+đến)\s+([^\n.;!?]+)",
            s,
            re.IGNORECASE,
        )
        if m_int:
            raw_int = re.split(r"\s+và\s+cách\s+trình\s+bày\b", m_int.group(1), flags=re.IGNORECASE)[0]
            raw_int = re.split(r"\s+hơn\s+là\b", raw_int, flags=re.IGNORECASE)[0]
            interest = _clean_phrase(raw_int)
            if (
                interest
                and "cách giải thích" not in interest.casefold()
                and not re.search(r"\b(?:gì|nào)\b", interest.casefold())
            ):
                if "interests" in updates:
                    updates["interests"] = f"{updates['interests']}, {interest}"
                else:
                    updates["interests"] = interest

    return updates


def merge_profile_facts(target: dict[str, str], incoming: dict[str, str]) -> dict[str, str]:
    """Merge extracted updates into a fact dict, handling multi-value style/interests."""

    for key, value in incoming.items():
        if key in {"response_style", "interests"} and key in target:
            existing_items = [x.strip() for x in target[key].split(",") if x.strip()]
            existing_cf = {x.casefold() for x in existing_items}
            for item in (x.strip() for x in value.split(",") if x.strip()):
                if item.casefold() not in existing_cf:
                    existing_items.append(item)
                    existing_cf.add(item.casefold())
            target[key] = ", ".join(existing_items)
        else:
            target[key] = value
    return target


def parse_profile_markdown(markdown: str) -> dict[str, str]:
    """Parse structured `User.md` lines back into `PROFILE_FIELDS` keys."""

    facts: dict[str, str] = {}
    for line in (markdown or "").splitlines():
        match = re.match(r"^\s*-\s+[^(]+\(([a-z_]+)\):\s*(.+?)\s*$", line)
        if match and match.group(1) in PROFILE_FIELDS and match.group(2):
            facts[match.group(1)] = normalize_text(match.group(2))
    return facts


def format_profile_markdown(user_id: str, facts: dict[str, str]) -> str:
    """Serialize profile facts as a clean deterministic Markdown document."""

    lines = [f"# User Profile: {user_id}", ""]
    for key, label in PROFILE_FIELDS.items():
        value = facts.get(key)
        if value:
            lines.append(f"- {label} ({key}): {value}")
    return "\n".join(lines).rstrip() + "\n"


def is_recall_prompt(message: str) -> bool:
    """Return True when the user message asks a question or requests memory recall."""

    norm = normalize_text(message)
    if not norm:
        return False
    if "?" in norm or _QUESTION_END_RE.search(norm):
        return True
    return bool(
        re.search(
            r"\b(?:nhắc lại giúp|nhắc lại cho|nhắc lại style|nhớ lại xem|tóm tắt|mô tả ngắn gọn mình là ai|có biết .+ không)\b",
            norm,
            re.IGNORECASE,
        )
    )


def answer_from_facts(facts: dict[str, str], message: str, empty_reply: str) -> str:
    """Build a deterministic answer from known facts without echoing stale/noise terms."""

    low = normalize_text(message).casefold()
    requested: list[str] = []

    def add_field(field_name: str) -> None:
        if field_name not in requested:
            requested.append(field_name)

    if re.search(r"\b(?:tên|là ai|biết .+ không)\b", low):
        add_field("name")
    if re.search(r"\b(?:ở đâu|nơi ở|nơi mình đang sống|còn ở|sống ở)\b", low):
        add_field("location")
    if re.search(r"\b(?:nghề|công việc|làm gì)\b", low):
        add_field("profession")
    if re.search(r"\b(?:style|kiểu trả lời|cách trả lời|trả lời như thế nào)\b", low):
        add_field("response_style")
    if re.search(r"\b(?:quan tâm|mối quan tâm|sở thích)\b", low):
        add_field("interests")
    if re.search(r"\b(?:đồ uống|thức uống|uống gì)\b", low):
        add_field("favorite_drink")
    if re.search(r"\b(?:món ăn|ăn gì)\b", low):
        add_field("favorite_food")
    if re.search(r"\b(?:nuôi con gì|thú cưng|nuôi gì)\b", low):
        add_field("pet")

    if re.search(r"\b(?:tóm tắt|mô tả ngắn gọn mình là ai)\b", low):
        for key in ("name", "profession", "location", "interests"):
            if key in facts:
                add_field(key)

    if not requested:
        requested = [k for k in PROFILE_FIELDS if k in facts]

    sentences: list[str] = []
    # Special yes/no residence check like "Mình có sống ở Đà Nẵng không?"
    if "location" in facts and re.search(r"\b(?:có sống ở|còn ở)\b", low):
        loc_val = facts["location"]
        if loc_val.casefold() in low:
            sentences.append(f"Đúng, nơi ở hiện tại của bạn là {loc_val}.")
        else:
            sentences.append(f"Không, nơi ở hiện tại của bạn là {loc_val}.")
        requested = [f for f in requested if f != "location"]

    templates = {
        "name": "Tên bạn là {v}.",
        "location": "Nơi ở hiện tại của bạn là {v}.",
        "profession": "Nghề nghiệp hiện tại của bạn là {v}.",
        "response_style": "Style trả lời bạn thích là {v}.",
        "interests": "Mối quan tâm của bạn gồm {v}.",
        "favorite_drink": "Đồ uống yêu thích của bạn là {v}.",
        "favorite_food": "Món ăn yêu thích của bạn là {v}.",
        "pet": "Bạn đang nuôi {v}.",
    }
    for key in requested:
        val = facts.get(key)
        if val:
            sentences.append(templates[key].format(v=val))

    if not sentences:
        return empty_reply
    return " ".join(sentences)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary preserving extracted facts and concise recent snippets."""

    if not messages:
        return ""

    facts: dict[str, str] = {}
    snippets: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        if role == "user":
            merge_profile_facts(facts, extract_profile_updates(content))
        short = content if len(content) <= 90 else content[:87].rstrip() + "..."
        snippets.append(f"- {role}: {short}")

    lines: list[str] = []
    if facts:
        fact_parts = [f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()]
        lines.append("Facts: " + "; ".join(fact_parts))

    cap = max(1, max_items) if max_items > 0 else 0
    if cap:
        lines.extend(snippets[-cap:])
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory manager keeping recent messages in full and summarizing older history."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "facts": {},
                "history_lines": [],
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary_text: str = entry["summary"]  # type: ignore[assignment]
        total_tokens = estimate_tokens(summary_text) + sum(
            estimate_tokens(m["content"]) for m in messages
        )

        keep = max(0, self.keep_messages)
        if total_tokens > self.threshold_tokens and len(messages) > keep:
            if keep == 0:
                older = list(messages)
                recent: list[dict[str, str]] = []
            else:
                older = messages[:-keep]
                recent = messages[-keep:]

            if older:
                facts: dict[str, str] = entry["facts"]  # type: ignore[assignment]
                history_lines: list[str] = entry["history_lines"]  # type: ignore[assignment]
                for msg in older:
                    msg_text = normalize_text(msg.get("content", ""))
                    if msg.get("role") == "user" and msg_text:
                        merge_profile_facts(facts, extract_profile_updates(msg_text))
                    if msg_text:
                        short = msg_text if len(msg_text) <= 80 else msg_text[:77].rstrip() + "..."
                        history_lines.append(f"- {msg.get('role', 'user')}: {short}")

                # Keep only a bounded number of compact history bullets so summary stays small.
                del history_lines[:-4]

                parts: list[str] = []
                if facts:
                    fact_str = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items())
                    parts.append(f"Facts: {fact_str}")
                parts.extend(history_lines)

                entry["messages"] = recent
                entry["summary"] = "\n".join(parts)
                entry["compactions"] = int(entry["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        entry = self.state[thread_id]
        return {
            "messages": [dict(m) for m in entry["messages"]],  # type: ignore[union-attr]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])  # type: ignore[arg-type]
