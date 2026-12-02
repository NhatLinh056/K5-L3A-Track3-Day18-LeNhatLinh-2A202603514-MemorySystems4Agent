# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Lê Nhật Linh
- MSSV: `2A202603514`
- Link repo và commit nền tảng khi thực hiện: `https://github.com/NhatLinh056/K5-L3A-Track3-Day18-LeNhatLinh-2A202603514-MemorySystems4Agent` (base commit `fab9df1`; trạng thái nộp là commit chứa toàn bộ code, log và báo cáo này).
- Môi trường thực tế: Python `3.14.4` trên Windows, chạy 100% offline (`LAB_FORCE_OFFLINE=1` / `force_offline=True`).
- Lệnh kiểm tra và tái hiện kết quả từ root repo:
  - `python lab/tools/check_frozen.py` (`FROZEN OK: 39/39 protected files match.`)
  - `python lab/tools/test_lab.py lab/tests/autograder -q` (27 passed)
  - `python lab/tools/test_lab.py lab/tests/student -q` (5 passed)
  - `python lab/tools/test_lab.py -q` (52 passed)
  - `python lab/src/benchmark.py` (chạy 2 lần độc lập đều cho cùng bảng kết quả)

## Thiết kế CP1–CP3

Hệ thống được tách thành ba lớp nhớ độc lập trong `lab/src/memory_store.py`, `lab/src/agent_baseline.py` và `lab/src/agent_advanced.py`:

1. **Token estimator (`estimate_tokens`)**: Chuẩn hóa văn bản bằng `normalize_text` (Unicode NFC + gộp khoảng trắng), trả `0` cho chuỗi rỗng/chỉ có khoảng trắng, và ước lượng `(len(stripped) + 3) // 4` cho chuỗi có nội dung. Hàm này được dùng thống nhất cho cả `BaselineAgent`, `AdvancedAgent`, `CompactMemoryManager` và benchmark.
2. **Hồ sơ bền vững `User.md` (`UserProfileStore`)**:
   - `path_for(user_id)` kiểm tra các ký tự/đường dẫn không an toàn (`/`, `\`, `:`, `..`, rỗng) để ném `ValueError`, giữ slug an toàn cho `user_id` chuẩn và gắn hậu tố SHA-256 rút gọn nếu có ký tự đặc biệt để không bao giờ trùng file giữa hai user hợp lệ, đồng thời kiểm tra `is_relative_to(root_dir.resolve())`.
   - Hỗ trợ `read_text` (trả `""` khi chưa có file), `write_text` (tạo thư mục cha, ghi UTF-8 với `newline="\n"`), `edit_text` (thay đúng 1 lần xuất hiện đầu tiên và trả `bool`), và `file_size`.
   - `AdvancedAgent` lưu hồ sơ có cấu trúc Markdown theo `PROFILE_FIELDS` thông qua `format_profile_markdown` và đọc lại từ đĩa qua `parse_profile_markdown` ở mỗi lượt trả lời, không phụ thuộc biến trên RAM khi khởi tạo lại instance.
3. **Trích xuất fact, xử lý correction và lọc nhiễu (`extract_profile_updates`)**:
   - Tách câu bằng `split_sentences`, bỏ qua câu hỏi (`?`, `_QUESTION_END_RE`), bỏ qua câu yêu cầu recall (`is_recall_prompt`) và các câu meta/ví dụ giả định (`đừng lấy`, `ví dụ cũ`).
   - Tách mệnh đề theo dấu câu và từ nối tương phản (`nhưng`, `chứ`, `dù`, `tuy nhiên`) để tách phần phủ định/lịch sử cũ (`không còn`, `chỉ là nơi`, `chỉ là câu đùa`, `lúc đầu mình nói`, `trước đó có nhắc`) khỏi mệnh đề khẳng định hiện tại.
   - Các trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`) được ghi đè khi có giá trị mới (đảm bảo correction xóa fact cũ khỏi `User.md`); các trường đa ý (`response_style`, `interests`) được gộp không trùng lặp bằng `merge_profile_facts`.
4. **Compact memory (`CompactMemoryManager`)**:
   - Lưu lịch sử theo từng thread; khi tổng token (`summary + messages`) vượt `threshold_tokens` và `len(messages) > keep_messages`, phần `recent` dài `keep_messages` được giữ nguyên văn, còn `older` được nén vào `summary` và tăng `compactions += 1`.
   - Trong `append`, các fact trích từ `older` được tích lũy vào bộ `facts` của thread và các snippet cũ được giới hạn tối đa 4 dòng gần nhất. Nhờ vậy khi compact lặp lại nhiều lần, fact ổn định ở đầu hội thoại (như tên người dùng) vẫn được bảo toàn trong `summary` trong khi kích thước summary vẫn bị chặn trên.
5. **Hai agent đối chứng**:
   - `BaselineAgent` (`CP2`) chỉ lưu `SessionState` theo `thread_id` trên RAM, không tạo `User.md`, luôn trả `compaction_count = 0` và `memory_file_size = 0`. Cùng thread vẫn trả lời được fact đã nói, sang thread mới sẽ quên.
   - `AdvancedAgent` (`CP3`) tách key thread theo `f"{user_id}::{thread_id}"` để tránh lẫn dữ liệu nếu hai user dùng chung `thread_id`. Thứ tự xử lý mỗi lượt: trích xuất & lưu `User.md` -> append message vào `CompactMemoryManager` -> tính prompt context (`User.md + summary + recent`, trong đó tin nhắn hiện tại nằm đúng một lần ở `recent`) -> sinh response từ `User.md` kết hợp ngữ cảnh thread hiện tại -> append response -> cập nhật `token_usage` và `prompt_token_usage`.

## Hai bảng benchmark CP4

Kết quả chạy thật từ `lab/src/benchmark.py` (lưu tại `lab/results/benchmark.txt`):

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------- | ----------------------- | -------------------- | ---------------- | --------------------- | ----------- |
| Baseline | 2827              | 12728                   | 0.00                 | 0.50             | 0                     | 0           |
| Advanced | 2815              | 25667                   | 1.00                 | 5.00             | 746                   | 0           |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------- | ----------------------- | -------------------- | ---------------- | --------------------- | ----------- |
| Baseline | 2577              | 21724                   | 0.00                 | 0.50             | 0                     | 0           |
| Advanced | 2614              | 10014                   | 1.00                 | 5.00             | 705                   | 10          |

**Định nghĩa phép đo và giao thức (`lab/src/benchmark.py`)**:

- **Cross-session recall (`recall_points`)**: Chuẩn hóa Unicode NFC và `casefold()` cho cả câu trả lời và `expected_contains`. Đủ toàn bộ chuỗi kỳ vọng = `1.0`, khớp một phần = `0.5`, không khớp chuỗi nào hoặc `expected_contains` rỗng = `0.0`.
- **Response quality (`heuristic_quality`, thang `0.0–5.0`)**:
  - Độ phủ thông tin (`0–3.5`): `3.5 * (số expected khớp / tổng expected)`, hoặc `2.5` nếu `expected` rỗng.
  - Tính có thông tin (`0–1.0`): `0.0` nếu câu trả lời chứa dấu hiệu không nhớ (`"chưa có thông tin"`, `"chưa thấy thông tin"`, `"không biết"`, `"chưa biết"`), ngược lại `1.0`.
  - Độ súc tích (`0–0.5`): `0.5` nếu độ dài chuỗi sau chuẩn hóa nằm trong `[10, 400]` ký tự, `0.25` nếu khác rỗng ngoài khoảng này, `0.0` nếu rỗng.
  - *Giới hạn*: Đây là heuristic xác định cho chế độ offline, không đánh giá được độ tự nhiên ngữ nghĩa hay lập luận của một LLM thật.
- **Phạm vi cộng token/memory/compaction**: `Agent tokens only` cộng token user + assistant ở mọi lượt (101 training + 14 recall cho Standard; 16 training + 3 recall cho Stress). `Prompt tokens processed` cộng tổng ngữ cảnh đưa vào ở từng lượt cho toàn bộ thread (gồm cả các thread recall mới). `Memory growth (bytes)` lấy hiệu kích thước `User.md` sau trừ trước cho mọi user trong suite. Mỗi suite chạy trong một `TemporaryDirectory` riêng qua `dataclasses.replace(config, state_dir=...)` để không dùng lại state giữa các suite hay giữa các lần chạy.
- **Đối chiếu 2 lần chạy**: Chạy `python lab/src/benchmark.py` hai lần liên tiếp trên state sạch cho ra 100% cùng bảng số liệu ở cả Standard và Stress.

## Phân tích và test CP5

1. **Recall qua instance mới**: Khi khởi tạo `AdvancedAgent` mới trỏ vào cùng `state_dir`, toàn bộ dữ kiện được đọc lại từ `User.md` trên đĩa (`UserProfileStore.read_text`), không dùng cache RAM nên vượt qua được ranh giới thread và instance. Ngược lại, `BaselineAgent` mất toàn bộ fact ngay khi đổi sang `thread_id` mới (`recall = 0.00`).
2. **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard)**: Mỗi conversation trong Standard chỉ có 10–11 lượt ngắn nên tổng context không vượt ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`). Do đó `AdvancedAgent` vừa giữ toàn bộ lịch sử trong thread giống `Baseline`, vừa cộng thêm toàn bộ nội dung `User.md` (tăng tới `746` bytes) ở mọi lượt training và recall, khiến `Prompt tokens processed` tăng từ `12728` lên `25667` (~2.02 lần). Đổi lại, recall tăng từ `0.00` lên `1.00`.
3. **Tác động của compact ở thread dài (Long-Context Stress)**: Khi hội thoại dài 16 lượt với nhiều đoạn văn tin tức dài, `AdvancedAgent` kích hoạt compact `10` lần, nén phần lịch sử cũ vào summary ngắn và chỉ giữ `keep_messages = 4` tin nhắn gần nhất. Nhờ vậy `Prompt tokens processed` giảm từ `21724` (Baseline) xuống `10014` (Advanced, giảm ~53.9%) trong khi vẫn đạt `Cross-session recall = 1.00`.
4. **Rủi ro của memory growth, fact sai, mất thông tin khi compact và giới hạn so khớp chuỗi**:
   - `User.md` tăng kích thước theo thời gian (`746` bytes ở Standard, `705` bytes ở Stress), làm chi phí prompt nền tăng ở mọi lượt về sau nếu không có cơ chế chọn lọc/decay.
   - Nếu heuristic trích xuất nhận nhầm câu hỏi hoặc nhiễu thành fact, fact sai sẽ nằm dai dẳng trong `User.md` và ảnh hưởng các phiên sau.
   - `CompactMemoryManager` ưu tiên giữ `Facts` + 4 dòng gần nhất nên có thể làm rơi chi tiết thảo luận tự do (như tên con số cụ thể trong các bản tin ở đầu Stress test) nếu chúng không nằm trong schema `PROFILE_FIELDS`.
   - Phép chấm recall dựa trên so khớp chuỗi con (`expected_contains`) có thể bị đánh lừa nếu câu trả lời nhắc lại cả giá trị cũ lẫn giá trị mới; vì vậy trong `answer_from_facts` cần trả lời trực tiếp giá trị hiện tại và không lặp lại từ khóa cũ trong câu hỏi.
5. **Kiểm thử cá nhân (`lab/tests/student/test_agents.py`) và lỗi đã phát hiện/sửa**:
   - 5 test trong `lab/tests/student/test_agents.py`: (1) `test_user_markdown_read_write_edit` kiểm tra CRUD, thay đúng 1 lần, trả `False` khi không tìm thấy, byte size và cách ly user; (2) `test_compact_trigger` kiểm tra ngưỡng kích hoạt, giữ đúng `keep_messages`, bảo toàn fact đầu sau nhiều lần compact và cách ly thread; (3) `test_cross_session_recall` kiểm tra Baseline quên ở thread mới còn Advanced nhớ qua instance mới kèm correction + lọc nhiễu câu đùa/đi họp; (4) `test_compact_reduces_prompt_load_on_long_thread` đối chứng tải prompt Baseline vs Advanced; (5) `test_extraction_unseen_user_and_question_guard` kiểm tra ngoài dataset với tên/thành phố/nghề nghiệp mới và câu hỏi recall.
   - Log kiểm tra lưu tại `lab/results/pytest-core.txt` (27 passed), `lab/results/pytest-student.txt` (5 passed) và `lab/results/benchmark.txt`.
   - **Lỗi thực tế đã phát hiện và sửa khi chạy benchmark/test**:
     1. Regex `[A-ZÀ-ỸĐ]` trong `_extract_location_from_clause` khớp nhầm chữ thường `"đã"` trong câu `"thông tin nơi ở đã thay đổi"` vì ký tự `đ` (`U+0111`) nằm trong khoảng Unicode giữa `À` (`U+00C0`) và `Ỹ` (`U+1EF8`). Đã sửa bằng kiểm tra `word[0].isupper()` trên từng từ.
     2. Câu yêu cầu recall như `"Nhắc lại giúp mình tên và style trả lời mình thích..."` không bị chặn trong `extract_profile_updates`, dẫn đến ghi đè fact sai vào `User.md` ngay lúc hỏi recall. Đã sửa bằng cách gọi `is_recall_prompt(s)` và siết điều kiện tên/nghề/món để loại câu hỏi.
     3. Ở test ngoài dataset (`"đang sống ở Hải Phòng và làm AI researcher"`), `_extract_profession_from_clause` bỏ sót vì cụm `"và làm"` chưa có trong pattern và bộ lọc từ khóa `"sống/ở"` áp lên toàn mệnh đề thay vì phần nghề nghiệp trích được. Đã sửa để kiểm tra nhiễu địa điểm trên chính `candidate` và bổ sung mẫu `"và làm"`.

## Bonus và tự đánh giá

- **Bonus (B1–B3)**: Không thực hiện (`0/10`). Toàn bộ bài nộp tập trung vào phần bắt buộc chạy offline, không cấu hình API key hay thư viện live.
- **Tự đánh giá phần bắt buộc (`100/100`)**:
  - `C1` (5/5): `estimate_tokens` ổn định, dùng chung, trả `0` cho chuỗi rỗng và số nguyên dương cho chuỗi có nội dung.
  - `C2` (10/10): `UserProfileStore` đủ CRUD, `edit_text` thay 1 lần, cách ly user và bảo vệ path traversal.
  - `C3` (15/15): `CompactMemoryManager` giữ recent messages, kế thừa fact khi nén nhiều lần, đếm đúng theo thread và giảm rõ rệt prompt load trên luồng dài.
  - `C4` (10/10): `BaselineAgent` nhớ trong thread, quên qua thread mới, không tạo `User.md`, đếm token đầy đủ.
  - `C5` (15/15): `AdvancedAgent` nhớ qua instance mới từ `User.md`, tính prompt gồm profile + summary + recent.
  - `C6` (10/10): xử lý đúng correction, bỏ qua câu hỏi, nơi đi họp và câu đùa; cách ly giữa các user.
  - `C7` (10/10): `recall_points` chuẩn hóa NFC/`casefold()`, `heuristic_quality` trong `0–5` có công thức và giới hạn rõ ràng, đủ 6 cột.
  - `C8` (10/10): đúng giao thức benchmark (recall ngay sau từng conversation, mỗi câu 1 thread mới, state sạch mỗi suite/lần chạy, 2 lần chạy giống nhau).
  - `C9` (5/5): hoàn thiện 4 test cốt lõi + 1 test mở rộng ngoài dataset với assertion quan sát được trong `lab/tests/student/test_agents.py`.
  - `C10` (10/10): đổi tên báo cáo đúng mẫu `2A202603514_LeNhatLinh.md`, đủ log chạy thật trong `lab/results/`, phân tích đầy đủ và trung thực.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phần hỗ trợ**: Sử dụng trợ lý AI lập trình để đọc toàn bộ cấu trúc repo, rà soát hợp đồng `docs/contracts.md`, gợi ý cấu trúc code cho CP1–CP5, thiết kế test cá nhân và chẩn đoán các lỗi regex tiếng Việt khi kiểm thử trên dữ liệu benchmark. Toàn bộ code, test, benchmark và log đều được chạy lại trực tiếp trên máy và kiểm chứng qua `check_frozen.py` cùng 52 test pytest.
- **Tài liệu tham khảo**: Tài liệu nội bộ trong `docs/` (`contracts.md`, `CHECKPOINTS.md`, `student_guide.md`, `exercises.md`, `RUBRIC.md`, `SUBMISSION.md`, `RULES.md`) và hai bộ dữ liệu trong `lab/raw-data/`.
- **Khó khăn và quyết định thiết kế**: Thách thức lớn nhất ở chế độ offline là xử lý tiếng Việt có câu ghép vừa chứa thông tin cũ/câu đùa vừa chứa thông tin hiện tại trên cùng một câu. Việc tách câu thành mệnh đề và kiểm tra tách biệt phần phủ định/nhiễu khỏi phần khẳng định giúp hệ thống tổng quát hóa tốt cho cả các câu ngoài dataset.
