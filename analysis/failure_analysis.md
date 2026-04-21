# Báo cáo Phân tích Thất bại (Failure Analysis Report)

## 1. Tổng quan Benchmark (run mới nhất)
- **Tổng số cases:** 52
- **Phân bố độ khó:** easy 25, medium 25, adversarial 2
- **Tỉ lệ Pass/Fail:** 47/5
- **Retrieval Metrics (Avg):**
  - Hit Rate@3: 1.00
  - MRR: 1.00
- **Điểm LLM-Judge trung bình (V2):** 3.78 / 5.0
- **Agreement Rate trung bình:** 0.73
- **Hiệu năng:** 239.16 giây cho 52 cases, latency trung bình 0.221 giây/case
- **Chi phí:** 50,146 tokens, tương đương 0.007522 USD
- **Regression gate:** BLOCKED do tổng thời gian benchmark vượt ngưỡng 2 phút/50+ cases.

## 2. Failure Clustering (theo dữ liệu benchmark mới)
| Nhóm lỗi | Số lượng | Dấu hiệu |
|---|---:|---|
| Fact-check quality drop (doc_004) | 5 | Các case `Câu hỏi 5-9 cho doc_004` đều có final_score = 2.0, agreement = 0.4. |
| Retrieval Miss | 0 | Không có miss retrieval (hit/mrr đều 1.0). |
| Judge instability / quota fallback | 7 | 7/52 case Gemini rơi deterministic fallback do quota/rate limit. |

## 3. Phân tích 5 Whys (3 case tệ nhất)

### Case #1: Câu hỏi 6 cho doc_004 (score = 2.0)
1. **Symptom:** Câu trả lời đúng hướng nhưng thiếu chi tiết nghiệp vụ của tài liệu `doc_004`.
2. **Why 1:** Agent dùng mẫu trả lời tổng quát từ excerpt, chưa synthesize các ràng buộc quan trọng.
3. **Why 2:** Không có bước post-processing để bảo đảm độ đầy đủ thông tin theo expected answer.
4. **Why 3:** Chưa có rubric nội bộ kiểm tra "coverage" trước khi trả lời cuối.
5. **Why 4:** Pipeline tối ưu tốc độ trước, chưa tối ưu độ sâu nội dung cho fact-check.
6. **Root Cause:** Thiếu tầng answer synthesis dựa trên context đã retrieve.

### Case #2: Câu hỏi 8 cho doc_004 (score = 2.0)
1. **Symptom:** Hai judge bất đồng mạnh (agreement 0.4), điểm cuối thấp.
2. **Why 1:** Nội dung trả lời biên giữa "đúng một phần" và "thiếu ý chính".
3. **Why 2:** Prompt judge accuracy hiện chưa ép tách rõ tiêu chí "đúng" và "đủ".
4. **Why 3:** Khi Gemini bị quota, một số lượt fallback làm tăng variance giữa 2 judge.
5. **Why 4:** Chưa có threshold retry chuẩn hóa riêng cho case disagreement cao.
6. **Root Cause:** Judge calibration và fallback policy chưa ổn định hoàn toàn dưới tải API thật.

### Case #3: Câu hỏi 9 cho doc_004 (score = 2.0)
1. **Symptom:** Trả lời thiếu các giới hạn quyền của AI assistant trong tài liệu.
2. **Why 1:** Câu trả lời ưu tiên tóm tắt ngắn thay vì liệt kê ràng buộc cụ thể.
3. **Why 2:** Không có template riêng cho câu hỏi policy/compliance.
4. **Why 3:** Chưa có bước kiểm tra entity/constraint coverage (ví dụ "không được phê duyệt tài chính").
5. **Why 4:** Dataset fact-check hiện chủ yếu dạng câu hỏi mô phỏng, chưa ép độ chi tiết đầu ra.
6. **Root Cause:** Thiếu cơ chế kiểm soát chất lượng semantic cho nhóm câu hỏi policy.

## 4. Kế hoạch cải tiến (Action Plan)
- [x] Chạy benchmark bằng API thật sau khi pin model Gemini chính: `gemini-flash-lite-latest`.
- [x] Đồng bộ lại report theo run mới nhất (`summary.json`, `benchmark_results.json`, `failure_analysis.md`).
- [ ] Thêm answer synthesis theo doc type (policy/compliance) để tăng độ đầy đủ fact-check.
- [ ] Bổ sung validator "coverage" (kiểm tra đủ ràng buộc chính trong câu trả lời).
- [ ] Giảm runtime benchmark dưới 120 giây bằng cách: giảm xung đột judge, giới hạn arbiter, tune batch/retry.
- [ ] Chuẩn hóa quota-handling cho Gemini (backoff + cap retry) để giảm fallback và tăng agreement.
