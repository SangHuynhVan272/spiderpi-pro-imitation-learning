# SpiderPi Pro Learning

[English](README.md) · [Hướng dẫn carry](docs/CARRY_GUIDE.vi.md)

Học bắt chước trên robot Hiwonder SpiderPi Pro bằng [LeRobot](https://github.com/huggingface/lerobot) 0.6.2. Một policy ACT, học từ 39 lượt mẫu, gắp khối khi robot đứng, đi khoảng 60 cm dọc vạch và thả khối vào cốc. Model tham chiếu đạt 10/10 lượt trên robot của môn học (26/11/2026).

Repo gồm code, file cấu hình mẫu và hướng dẫn từng bước. Bạn tự thu dữ liệu và tự train model. Repo không chứa dataset, checkpoint hay file hiệu chuẩn đã đo.

## Quy trình

| Bước | Lệnh (chi tiết trong hướng dẫn) |
|---|---|
| Lấy mã nguồn | `git clone https://github.com/SangHuynhVan272/spiderpi-pro-imitation-learning.git && cd spiderpi-pro-imitation-learning` |
| Cài PC | `conda create -y -n spiderpi python=3.12`, `conda activate spiderpi`, `bash kit5_arm_act/scripts/00_setup_pc.sh`, rồi sửa `kit5_arm_act/config.env` |
| Chuẩn bị robot | `kit5_arm_act/scripts/01_deploy_pi.sh`, `03_calibrate.sh`, `03_home.sh --set` |
| HOME carry, boot pad | `kit5_walk_act/tools/carry_set_home.py`, `KIT5_TASK=carry bash scripts/02_boot_pad.sh --walk` |
| Thu dữ liệu | `KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_<tên> bash scripts/06_record.sh 10` |
| Tạo dataset | `KIT5_CARRY_RAW=spiderpi_carry_<tên> bash scripts/10_carry_pipeline.sh build` (gán nhãn ý định, cắt đoạn chờ, che trạng thái chân) |
| Train | `bash scripts/10_carry_pipeline.sh train local act_spiderpi_carry` |
| Chọn checkpoint | `bash scripts/10_carry_pipeline.sh select act_spiderpi_carry` |
| Chạy robot | `bash scripts/11_carry_eval.sh demo` |

Làm theo [docs/CARRY_GUIDE.vi.md](docs/CARRY_GUIDE.vi.md) từ đầu đến cuối. Tài liệu giải thích từng lệnh, quy tắc lái, các số liệu nên đạt và giới hạn của kết quả.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `plugins/lerobot_robot_spiderpi` | Plugin robot cho LeRobot: client trên PC, host trên Pi (servo tay, kênh chân, `--write-changed-joints`), setup contract |
| `plugins/lerobot_teleoperator_spiderpi` | Teleop tay cầm có IK cho tay và luồng pad của carry; bộ thu với trạng thái READY/SAVE/huỷ |
| `kit5_arm_act/` | Phần chuẩn bị dùng chung: venv PC, `config.env.example`, deploy lên Pi, hiệu chuẩn, HOME, host; chương trình Pi trong `pi/` |
| `kit5_walk_act/` | Bài carry: `carry.env`, script thu / train / chọn / đánh giá robot, carry guard, tool gán nhãn và che trạng thái, boot pad walk |
| `tests/`, `kit5_walk_act/tests/` | Test không cần phần cứng (không robot, GPU hay mạng) |
| `tools/check_public.py` | Kiểm tra trước khi chia sẻ: đường dẫn máy, địa chỉ, bí mật, file tài sản |

## Kiểm tra không cần phần cứng

```bash
conda activate spiderpi
python tools/check_public.py
python -m pytest -q
```

## Phạm vi

Code này được xây dựng và kiểm chứng trên một robot của môn học với image của hãng. Đọc ghi chú an toàn trong hướng dẫn trước khi chạy trên robot của bạn: đỡ tay khi servo nhả lực, và dọn trống quanh chân. Code dùng [giấy phép MIT](LICENSE); xem [ghi chú bên thứ ba](THIRD_PARTY_NOTICES.md). Đây không phải gói chính thức của Hiwonder.
