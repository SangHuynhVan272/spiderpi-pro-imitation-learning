# Kiểm chứng bản clone — 04/12/2026

Hai phiên thu thao tác tay cầm trên cùng robot, cùng code lõi và setup contract; chỉ thay địa chỉ kết nối và tên dataset. Runtime clone nằm riêng trên Pi. Không dùng các lượt này để tuyên bố tỷ lệ thành công của policy.

| Kiểm tra | LAN | Wi-Fi |
|---|---:|---:|
| Lượt lưu liên tiếp / yêu cầu | 5 / 5 | 5 / 5 |
| Frame dữ liệu và video giải mã được | 2 123 | 1 973 |
| Tự thoát / ACK timeout | 0 | 0 |
| Mã thoát phiên | 0 | 0 |
| FPS cấu hình | 15 | 15 |
| Tốc độ thu thực tế xấp xỉ (frame/s) | 14,82–14,95 | 13,48–14,14 |
| Cảnh báo vòng lặp PC chậm | 102 | 626 |
| Chu kỳ servo dùng lại phản hồi liên tiếp, lớn nhất | 2 | 3 |
| Kiểm tra đầy đủ metadata, số liệu và video | PASS | PASS |
| Host clone dừng, boot pad gốc nhận lại quyền | PASS | PASS |

Tốc độ thực tế được ước lượng từ số frame và thời gian thực ở dòng tiến trình cuối mỗi lượt, không phải FPS được khai báo trong video. Không đổi FPS để làm phép so sánh này. Wi-Fi có nhiều cảnh báo chậm hơn; dữ liệu vẫn nhất quán theo kiểm tra số liệu/video, nhưng cảnh báo tốc độ không được coi là đã xử lý.

USB Wi-Fi của PC ban đầu không quét thấy mạng nào. Rút/cắm lại USB khôi phục kết nối. Cáp LAN vẫn cắm khi thử Wi-Fi; đường tới địa chỉ hotspot được xác nhận đi qua USB Wi-Fi. Trạng thái này không phải lỗi recorder và không chứng minh một thay đổi code đã sửa driver Wi-Fi. Profile NetworkManager đã tắt power saving; máy thử còn thiếu `iw` để đọc trạng thái trực tiếp của driver. Hướng dẫn cài mới đã bao gồm `iw`.

Một lần thử đầu chưa lưu lượt nào: sau khi báo tay cầm không nhận nút, người vận hành đã bắt đầu thu trong lúc kiểm tra; agent dừng lượt đó ở khoảng 19 s. Đây là thao tác dừng của agent, không tính là chương trình tự thoát. Các phiên 5 lượt trong bảng là hai lần chạy liên tiếp đầy đủ sau đó. Không xoá hoặc gộp log lần thử bị ngắt.

Dự án gốc trên PC được đối chiếu bằng hash; runtime, calibration và unit boot pad gốc trên Pi được kiểm tra riêng. Các thay đổi GitHub nằm trong clone. Sau thử, boot pad gốc được khôi phục trạng thái hoạt động; không cài boot pad clone tự khởi động.

Đã sửa thêm wrapper xoay log để tránh cảnh báo glob ở lần chạy đầu khi shell SSH là zsh, và trả mã lỗi khi kiểm tra dataset cuối phiên không đạt. Hai thay đổi này nằm ở xử lý log/báo lỗi sau phiên, không thay lõi điều khiển hoặc thông số đã thử trên robot.

Kết quả trên xác nhận bản clone đã hoàn tất hai phiên thu ngắn qua LAN và Wi-Fi, không tái hiện lỗi tự thoát. Nguyên nhân cuối cùng của lần mất phản hồi servo trước đó vẫn chưa được xác định; chưa có bằng chứng đủ dài để tuyên bố lỗi gián đoạn đã bị loại bỏ. Chất lượng gắp/thả từng lượt và tỷ lệ thành công policy chưa được chấm trong phép kiểm tra này. Dữ liệu, calibration, log và backup riêng không được đưa vào GitHub.

## English

The isolated clone completed two five-episode sessions with the same setup contract: LAN (2,123 frames) and Wi-Fi (1,973 frames). Both exited cleanly, passed full numeric/video validation and restored the original boot pad. No dropout or ACK timeout occurred. Approximate measured capture rates were 14.82–14.95 Hz on LAN and 13.48–14.14 Hz on Wi-Fi, with nominal FPS fixed at 15. Wi-Fi produced more slow-loop warnings. An earlier agent-interrupted attempt is preserved separately and is not counted as an automatic dropout. These short trials do not establish long-duration reliability or a policy success rate, and do not establish the root cause of the earlier servo-feedback loss.

Kiểm tra phần mềm cuối: **379/379 test đạt** (97,77 s), 44 file shell qua kiểm tra cú pháp, manifest 160 file đạt (121 file giữ nguyên byte theo snapshot), public audit 195 file đạt và whitespace đạt. Trước hai chỉnh sửa wrapper cuối, bản xuất sạch không có config/data cục bộ đã đạt 378 test. Tất cả thay đổi vẫn ở clone, chưa push GitHub.

Sau cả hai phiên thu: đối chiếu **152/152 file gốc trên PC** và **27/27 file gốc trên Pi**, không có mismatch. Boot pad gốc active/running; không có host clone còn chạy.
