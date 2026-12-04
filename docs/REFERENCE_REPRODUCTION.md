# Tái lập từ chương trình tham chiếu / Reference reproduction

Bản GitHub cung cấp quy trình để người khác đo cấu hình robot, thu dữ liệu, train và đánh giá. Chạy được pipeline chưa đồng nghĩa đạt lại tỷ lệ thành công của robot tham chiếu. Dữ liệu, checkpoint và phép thử robot mới cần được kiểm chứng riêng.

## Nguồn chương trình

Mốc nguồn: `b4eb096de1b200498b246b7171aa2237dda27d32`. Bản xuất được đối chiếu với snapshot dự án gốc dùng cho báo cáo/video ngày 30/11/2026. Một số công cụ video/eval trong snapshot đã có thay đổi cục bộ so với commit này; manifest ghi riêng hash commit, hash snapshot và hash bản xuất, không coi chúng là một.

[reference_manifest.json](reference_manifest.json) liệt kê từng file tham chiếu và lý do thích nghi. Lõi host, client, giao thức, servo bus, recorder và gait được giữ theo snapshot. Các thay đổi có chủ đích của bản xuất gồm đường dẫn tương đối, deploy vào thư mục riêng, chuyển giao controller tạm thời, hiển thị lỗi/kiểm tra, giao diện CLI công khai, và bù hướng trong phiên pad để khớp lúc thu.

Không chỉnh dự án gốc trên PC để sửa bản GitHub. Trên Pi, bản clone dùng `~/kit5_clone` và `~/kit5walk_clone`; mỗi thư mục có venv và calibration riêng. Deploy không thay chương trình, cache calibration hay file dịch vụ gốc. Khi điều khiển, các chương trình vẫn dùng chung phần cứng: chỉ chạy một phiên. Các boot pad đang hoạt động được tạm dừng khi cần và khôi phục sau phiên. `02_boot_pad.sh --walk` là phiên kiểm tra trực tiếp, giữ terminal mở rồi Ctrl+C để kết thúc; không cài boot service mới.

## Dữ liệu 50 → 39 → 34/5

Bộ gốc có 50 lượt thô (23 009 frame), chọn giữ 39 lượt, sau xử lý còn 16 356 frame. Chia 34 lượt train và 5 lượt validation. Chỉ số đều bắt đầu từ 0.

- Lượt thô giữ lại: `0,1,2,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,26,27,28,30,31,33,37,39,40,43,44,45,46,47,48,49`.
- Validation trong **dataset sau lọc, đã đánh số lại**: `6,14,24,31,35`.
- `eval/recording_plan_carry.csv` chứa 50 lượt kế hoạch, cùng nội dung kế hoạch v4 tham chiếu.

**Dữ liệu mới:** làm bước 1–7 trong README, xem lại từng lượt rồi dùng pipeline công khai. Mặc định build lấy mọi lượt. Nếu cần lọc, đặt `KIT5_CARRY_KEEP` là các chỉ số thô bạn đã xem và chấp nhận, trước khi build; chọn `KIT5_VAL_HOLD_OUT` theo chỉ số sau lọc. Không chép danh sách chỉ số tham chiếu vào một bộ thu khác.

```bash
cd kit5_walk_act
export KIT5_CARRY_RAW=spiderpi_carry_team1
# Tuỳ chọn sau khi xem dữ liệu: export KIT5_CARRY_KEEP=0,1,3,4,6,7,8,9
bash scripts/10_carry_pipeline.sh build
bash scripts/10_carry_pipeline.sh train --policy.device=cuda
bash scripts/10_carry_pipeline.sh select
bash scripts/11_carry_eval.sh verify
```

**Có đúng dữ liệu gốc:** đặt bộ 50 lượt gốc (bao gồm video, metadata, KIT5_SETUP.json) vào `kit5_walk_act/data/spiderpi_carry_v4/` trong clone, không dùng symlink sang dự án gốc. Script gốc được giữ để dựng đúng lựa chọn 39 lượt và split:

```bash
cd kit5_walk_act
unset KIT5_CARRY_RAW KIT5_CARRY_KEEP KIT5_VAL_HOLD_OUT KIT5_CARRY_TRAIN_NAME
bash scripts/16_carry_v4_pipeline.sh build
bash scripts/16_carry_v4_pipeline.sh train local
bash scripts/16_carry_v4_pipeline.sh select
```

Không ghi đè dataset đã build: dùng tên đích mới khi thử cấu hình khác. Repo chưa kèm bộ dữ liệu hoặc trọng số gốc. Vì vậy người chỉ clone repo hiện tái lập được quy trình với dữ liệu tự thu; chưa thể kiểm chứng độc lập kết quả model gốc chỉ từ repo. Kết quả 10/10 ngày 26/11 và video final 18/20 ngày 30/11 là hai phiên khác nhau, không phải kết quả test của bản clone hiện tại.

## Kiểm tra trước khi chia sẻ

Từ thư mục gốc clone, kích hoạt môi trường LeRobot rồi chạy:

```bash
bash tools/check_release.sh
```

Lệnh kiểm tra toàn bộ test không dùng robot, cú pháp shell, provenance và nội dung công khai; log chi tiết được giữ trong `evidence/release_checks/`. `00_doctor.sh` in PASS/TODO/FAIL, lưu JSON đầy đủ; có thể gọi tool Python với `--json` khi cần đọc bằng máy. Doctor không kiểm tra phần cứng.

Khi lỗi ở bước 6, giữ log recorder và host, trạng thái episode và các lượt đã lưu. Thông báo ACK timeout trên PC có thể là hậu quả host đã dừng; phải xem nguyên nhân phía Pi. Lần gián đoạn đã điều tra có lỗi mất phản hồi servo trên host. Chưa xác định nguyên nhân cuối cùng ở bus/board/nguồn/phần mềm; không coi thay mạng hoặc test offline đạt là đã sửa lỗi phần cứng. Sau khôi phục bản final, bản clone chạy trong runtime riêng đã thu liên tiếp 5 lượt qua LAN (2 123 frame), đọc lại dữ liệu và giải mã video đều đạt, thoát phiên và trả boot pad thành công. Đây là phép thử ổn định thu ngắn, không phải tỷ lệ thành công của policy và chưa chứng minh đã loại bỏ mọi nguyên nhân lỗi servo. Bản clone cũng đã thu liên tiếp 5 lượt Wi-Fi (1 973 frame), dữ liệu và video đạt kiểm tra đầy đủ, không tự thoát. Cùng setup contract với LAN; chỉ đổi địa chỉ kết nối. Wi-Fi có nhiều cảnh báo vòng lặp chậm hơn. Đây là kết quả kiểm tra ngắn trên robot này, không bảo đảm loại bỏ lỗi gián đoạn lâu dài.

## English

The export preserves the reference control/recording core and documents every packaging adaptation in the manifest. It uses private Pi runtimes and temporary controller handoffs rather than replacing the original autostart services. The foreground pad check must pass before recording; close it with Ctrl+C first.

The reference selected 39 of 50 raw episodes and used a 34/5 train/validation split. Raw keep indices and renumbered validation indices are listed above. For new demonstrations, review your own episodes and use the public pipeline; never reuse the reference indices blindly. The retained original pipeline reproduces the historical filtering when the exact original data are available. Data and weights are not bundled, so cloning alone does not reproduce the reported model score. Run `bash tools/check_release.sh` for software/package checks; real-hardware collection and evaluation remain separate validation steps.

Bảng kiểm chứng LAN/Wi-Fi và giới hạn kết luận: [Validation 04/12/2026](VALIDATION_20261204.md).
