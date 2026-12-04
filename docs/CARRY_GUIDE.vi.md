# Carry: tái lập policy gắp, mang và thả khối

[English](CARRY_GUIDE.md) · [README](../README.vi.md)

Hướng dẫn này đi từ một bản clone mới đến lượt chạy carry trên robot. Đây là các lệnh đã tạo ra model tham chiếu (checkpoint `025000`). Ngày 26/11/2026 model này đạt 10/10 trên robot của môn học.

**Nhiệm vụ.** Robot đứng ở vạch xuất phát. Robot gắp khối 4 cm (đỏ hoặc xanh lá) đặt thẳng ở tâm ô 5 × 5 cm. Robot đưa tay về tư thế mang (HOME), đi dọc vạch băng keo đen và thả khối vào cốc cách khoảng 60 cm. Thành công là khối nằm trong cốc trong 120 s, không có người can thiệp.

**Policy nhìn gì và làm gì.** Một policy ACT chạy cả lượt ở 15 Hz.

- Đầu vào: camera trên tay (640×480 RGB) và trạng thái 8 chiều: 5 vị trí khớp tay và 3 kênh chân, 3 kênh này luôn đặt bằng 0.
- Đầu ra: 5 lệnh khớp tay (xung servo) và 3 lệnh chân (vx, vy, wz). Host đổi lệnh chân thành bước đi của hãng.

Repo này không chứa dataset và checkpoint. Bạn tự thu dữ liệu và tự train. Các số tham chiếu bên dưới cho biết kết quả nên gần với gì.

## Mục lục

0. [Cần chuẩn bị](#0-cần-chuẩn-bị)
1. [Cài PC](#1-cài-pc)
2. [Mạng và SSH](#2-mạng-và-ssh)
3. [Chuẩn bị robot: deploy, hiệu chuẩn, HOME](#3-chuẩn-bị-robot-deploy-hiệu-chuẩn-home)
4. [HOME carry và boot pad](#4-home-carry-và-boot-pad)
5. [Điều khiển tay cầm](#5-điều-khiển-tay-cầm)
6. [Thu dữ liệu](#6-thu-dữ-liệu)
7. [Xem lại các lượt](#7-xem-lại-các-lượt)
8. [Tạo dataset train](#8-tạo-dataset-train)
9. [Train ACT](#9-train-act)
10. [Chọn checkpoint offline](#10-chọn-checkpoint-offline)
11. [Đánh giá trên robot](#11-đánh-giá-trên-robot)
12. [Phần model học và phần luật](#12-phần-model-học-và-phần-luật)
13. [Kết quả tham chiếu và ghi chú trung thực](#13-kết-quả-tham-chiếu-và-ghi-chú-trung-thực)
14. [Xử lý sự cố](#14-xử-lý-sự-cố)

## 0. Cần chuẩn bị

- **Robot.** SpiderPi Pro (18 servo chân, tay 5 bậc tự do là servo 21–25) chạy image Raspberry Pi và SDK của hãng. User mặc định `pi`; SDK ở `/home/pi/spiderpi/spiderpi_sdk/common_sdk`. Cần thêm camera tay và đầu thu tay cầm USB của hãng cắm vào Pi.
- **PC.** Ubuntu có GPU NVIDIA để train. Môn học dùng RTX 5070 Ti: 40 000 bước mất khoảng 40 phút. CPU vẫn chạy được test và suy luận, nhưng chậm. Nối PC với Pi bằng cáp Ethernet (dùng adapter USB–Ethernet nếu cần), hoặc qua Wi-Fi bằng hotspot của Pi (mục 2).
- **Đường chạy.** Sàn phẳng, vạch băng keo đen dài khoảng 60 cm, vạch xuất phát, ô 5 × 5 cm ở đầu đường để đặt khối, và cốc ở cuối vạch. Giữ ánh sáng và vị trí cốc như nhau trong suốt quá trình.

## 1. Cài PC

**Lấy mã nguồn.** Cài công cụ hệ thống, rồi clone repository này:

```bash
sudo apt install git openssh-client rsync network-manager iproute2 ffmpeg iw
git clone https://github.com/SangHuynhVan272/spiderpi-pro-imitation-learning.git
cd spiderpi-pro-imitation-learning
```

Các lệnh ở mục 1–3 chạy từ thư mục này. Từ mục 4 trở đi, lệnh carry chạy trong `kit5_walk_act` (mỗi mục có ghi).

**Môi trường Python (conda).** Cài [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) nếu máy chưa có. Sau đó tạo một môi trường riêng cho môn học và chạy script cài đặt trong đó:

```bash
conda create -y -n spiderpi -c conda-forge --override-channels python=3.12
conda activate spiderpi
bash kit5_arm_act/scripts/00_setup_pc.sh            # PC không có GPU NVIDIA: TORCH_BACKEND=cpu bash ...
```

Script cài theo thứ tự:

1. PyTorch 2.11 và torchvision 0.26 (bản CUDA 12.8, hoặc bản CPU);
2. LeRobot 0.6.2 đúng commit đã ghim, cùng pyzmq, pygame, accelerate và pytest (`kit5_arm_act/requirements-pc.txt`);
3. hai plugin của repository này ở chế độ editable (`plugins/`), nên sửa code là có tác dụng ngay.

Sau đó script chạy test plugin, tạo `kit5_arm_act/config.env` từ `config.env.example` và đặt `LEROBOT_PY` trong đó là Python của môi trường này. Cần khoảng 6 GB ổ đĩa và 5–15 phút. Kiểm tra GPU:

```bash
python -c "import torch, lerobot; print(torch.__version__, torch.cuda.is_available())"   # True trên PC có GPU
```

Mỗi khi mở terminal mới, chạy `conda activate spiderpi` trước khi dùng script.

Không dùng conda: cài [uv](https://docs.astral.sh/uv/getting-started/installation/), chạy `conda deactivate` nếu đang có môi trường conda, rồi chạy cùng script. Script sẽ tạo venv ở `~/.local/share/kit5/lerobot` (mỗi terminal chạy `source ~/.local/share/kit5/lerobot/bin/activate`).

`kit5_arm_act/config.env` đã trỏ sẵn tới hotspot Wi-Fi của robot này (`PI_HOST="pi@192.168.149.1"`); dùng dây thì đặt `PI_MAC` (bước 2). Bước 2 cũng kiểm tra `CAMERA_INDEX`. Giữ `TRAIN_BATCH="8"`. Sau đó kiểm tra phía PC; bước này chạy được khi robot đang tắt:

```bash
bash kit5_arm_act/scripts/00_doctor.sh
```

Mọi script đều đọc `kit5_arm_act/config.env`. Các script walk/carry đọc thêm `kit5_walk_act/walk.env`, và khi có `KIT5_TASK=carry` thì đọc thêm `kit5_walk_act/carry.env`.

## 2. Mạng và SSH

PC nói chuyện với Pi qua dây (LAN) hoặc qua hotspot Wi-Fi riêng của Pi. Cả hai đường đều chở cùng dữ liệu ZeroMQ, nên thu dữ liệu, chuẩn bị dữ liệu train và đánh giá đều làm giống nhau; không cần ROS hay rosbridge. Chọn một trong hai.

**Cách A: dây LAN.** Cắm dây Ethernet từ Pi vào PC (dùng adapter USB Ethernet trên PC cũng được). Tạo profile trên PC một lần (tên adapter xem bằng `ip -br link`, dạng `enx…`):

```bash
nmcli connection add type ethernet ifname <enx...> con-name kit5-pi-direct \
  ipv4.method shared ipv4.addresses 10.42.1.1/24 ipv4.never-default yes \
  ipv6.method ignore connection.autoconnect yes
```

Mỗi buổi: cắm dây, bật robot, chờ khoảng 40 s, rồi tìm Pi theo `PI_MAC` trên đường dây:

```bash
bash kit5_arm_act/scripts/00_find_pi.sh
```

**Cách B: Wi-Fi.** PC cần card Wi-Fi hoặc dongle USB. Mỗi robot làm một lần: cố định hotspot của Pi (qua dây, hoặc qua hotspot đang có). `wifi.service` của hãng dựng lại hotspot mỗi lần boot và có lúc lên ở chế độ mở, sai kênh hoặc sai IP; các lệnh dưới đây giữ một hotspot cố định thay cho nó:

Trong phiên SSH trên Pi (`ssh pi@192.168.149.1`, hoặc địa chỉ trên dây; mật khẩu `raspberrypi`):

```bash
sudo systemctl disable wifi.service
C=HW-54001210
sudo nmcli -s -g 802-11-wireless-security.psk con show "$C"
sudo nmcli con modify "$C" 802-11-wireless.mode ap ipv4.method shared ipv4.addresses 192.168.149.1/24 \
  wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp \
  wifi.band bg wifi.channel 11 wifi.powersave 2 connection.autoconnect yes
sudo nmcli con up "$C"
```

`C` là profile hotspot (SSID) của robot. Nếu dòng `show` không in gì, thêm `wifi-sec.psk '<mật khẩu>'` vào lệnh `modify`. Lệnh cuối khởi động lại hotspot: Wi-Fi rớt khoảng 10 s và phiên SSH ngừng phản hồi. Thoát khỏi Pi (nếu terminal không phản hồi, nhấn Enter rồi gõ `~.`), vì các lệnh tiếp theo chạy trên PC:

```bash
exit
```

Mỗi PC làm một lần: kết nối hotspot `HW-54001210`, tắt tiết kiệm pin rồi kết nối lại (cài đặt chỉ có tác dụng với kết nối mới; `00_find_pi.sh` cảnh báo nếu tiết kiệm pin còn bật):

```bash
nmcli --ask dev wifi connect HW-54001210
nmcli con modify HW-54001210 802-11-wireless.powersave 2 connection.autoconnect-priority 10
nmcli con up HW-54001210
```

Mỗi buổi: bật robot, chờ khoảng 40 s tới khi PC vào được hotspot, rồi chạy:

```bash
bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1
```

**Cả hai cách, lần đầu trên một PC:** cài khoá SSH (user `pi`, mật khẩu mặc định `raspberrypi`; trên dây dùng địa chỉ `00_find_pi.sh` tìm được).

```bash
ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
ssh-copy-id pi@192.168.149.1
ssh -o BatchMode=yes pi@192.168.149.1 true
```

`00_find_pi.sh` cập nhật `PI_HOST` và `CAMERA_INDEX` trong `config.env`, và đặt giờ Pi theo PC khi lệch quá 2 s (hotspot không có Internet nên Pi không tự đồng bộ giờ được). Chạy lại mỗi khi đổi giữa dây và Wi-Fi.

Lưu ý khi dùng Wi-Fi:

- Nhiều robot cùng phòng thì cho mỗi robot một kênh 2,4 GHz khác nhau (1, 6 hoặc 11). Tránh kênh 36, kênh mặc định của mọi robot Hiwonder.
- Tắt tự kết nối các mạng Wi-Fi khác trên card của PC để card luôn ở mạng của robot.
- Muốn trả lại cấu hình của hãng: `sudo systemctl enable wifi.service` rồi khởi động lại Pi.

Trên robot của môn học, sau khi cố định hotspot, luồng 15 Hz ảnh 60 KB chạy 25 phút không đứt lần nào. Một lượt carry thật qua Wi-Fi thành công, với vòng điều khiển 15 Hz và tuổi ảnh camera như khi dùng dây (trung vị 19 ms, tối đa 50 ms). Băng 2,4 GHz trong phòng đông nên khoảng giữa hai khung lên tới khoảng 210 ms (p99), so với dưới 50 ms khi dùng dây; dây vẫn là đường có độ trễ thấp nhất.

## 3. Chuẩn bị robot: deploy, hiệu chuẩn, HOME

Deploy dùng thư mục riêng trên Pi: `~/kit5_clone` và `~/kit5walk_clone`, mỗi thư mục có `.venv` và `calibration/` riêng. Không ghi đè chương trình gốc, cache hiệu chuẩn hay file dịch vụ khởi động. Phiên điều khiển tạm dừng boot pad đang chạy rồi khôi phục trạng thái trước đó khi kết thúc. Chỉ mở một phiên điều khiển.

Carry dùng lại file hiệu chuẩn và HOME đã đo của bài tay (arm task), với môi trường Pi riêng, nên làm các bước này trước. Chạy từ thư mục gốc của repo.

```bash
bash kit5_arm_act/scripts/01_deploy_pi.sh           # code vào ~/kit5_clone trên Pi, venv có pyzmq + pygame
bash kit5_arm_act/scripts/02_kit_check.sh           # SDK, dịch vụ của hãng, servo 21-25, camera, pin (không cử động)
bash kit5_arm_act/scripts/03_calibrate.sh           # ĐỠ TAY: servo nhả lực, đưa từng khớp hết tầm
bash kit5_arm_act/scripts/03_home.sh --default      # tay tự tới HOME cố định 499,470,60,240,111, Enter để lưu
```

- `03_calibrate.sh` ghi `kit5_arm_act/calibration/<ROBOT_ID>.json`, rồi báo lỗi nếu HOME `499,470,60,240,111` nằm ngoài tầm đo được (hay gặp nhất: kẹp chưa mở hết, MIN lớn hơn 111). Hiệu chuẩn lại và đưa khớp được nêu tới tận cùng.
- `03_home.sh --default` đưa tay tới HOME cố định `499,470,60,240,111` (tư thế của dữ liệu mẫu; không đặt bằng tay), kiểm tra độ chùng (tối đa 20 xung) và góc camera, rồi ghi `kit5_arm_act/calibration/task_home.json`, rồi đặt `HOME_PULSES` và `HOME_VERIFIED="true"` trong `config.env`.

## 4. HOME carry và boot pad

Từ đây mọi lệnh chạy trong `kit5_walk_act/`.

```bash
cd kit5_walk_act
bash scripts/01_deploy_pi.sh                        # code walk/carry vào ~/kit5walk_clone (không đụng ~/kit5_clone)
```

**HOME carry.** Bài carry có file HOME riêng với cùng tư thế cố định `499,470,60,240,111`: tư thế đầu mỗi lượt, và là tư thế tay quay về khi nhấn START sau khi gắp (kẹp vẫn đóng giữ khối). Bật host với HOME của bài tay. Sau đó `carry_set_home.py` đưa tay tới tư thế đích, lấy trung bình phản hồi servo trong 1 s rồi lưu. Tool từ chối tư thế bị chùng quá 20 xung hoặc không phải tư thế XYZ ổn định. Tool cũng lưu một ảnh camera vào `evidence/carry/`.

```bash
bash scripts/04_start_host.sh --bg
python tools/carry_set_home.py --ip 192.168.149.1 --goal 499,470,60,240,111   # tư thế của môn học: base,shoulder,elbow,wrist,gripper
bash scripts/04_start_host.sh --stop
```

Xem ảnh đã lưu. Ảnh phải thấy ô đặt khối và kẹp phải đang mở. `HOME_PULSES` trong `carry.env` đã là `499,470,60,240,111`; script từ chối nếu khác với file đã lưu. Chép code và HOME carry vào thư mục Pi riêng, rồi mở phiên kiểm tra tay cầm:

```bash
KIT5_TASK=carry bash scripts/01_deploy_pi.sh        # chép thêm calibration/carry_home.json
KIT5_TASK=carry bash scripts/02_boot_pad.sh --walk  # kiểm tra trực tiếp: giữ terminal mở
```

### Bắt buộc: kiểm tra tay cầm trước khi thu dữ liệu

**Dùng tay cầm điều khiển thử khi lệnh thứ hai đang chạy; giữ terminal này mở.** Ở terminal khác, chạy `bash scripts/02_boot_pad.sh --status` trong `kit5_walk_act/`: `clone_pad_pids` phải có PID. Phiên này không cài dịch vụ tự khởi động. Kiểm tra xong, nhấn **Ctrl+C**, chờ boot pad trước đó được khôi phục rồi mới sang bước 6.

1. Đặt robot ở đầu vạch, hướng thẳng dọc vạch. Boot pad carry mở ở chế độ tay XYZ (2 tiếng bíp). Thử nhẹ các cần và R2: kiểm tra tay và kẹp phản hồi theo hướng dẫn ở mục 5.
2. Nhấn **START**. Kiểm tra tay về HOME, giữ nguyên trạng thái kẹp và chuyển sang chế độ đi WALK (1 tiếng bíp).
3. Giữ **D-pad lên đủ 9 bước tiến**, rồi thả. Quan sát robot có bám theo vạch mà không cần bẻ lái không. Các lần xoay phải ngắn sau bước tiến 2, 5 và 8 là bù trôi tự động; không tính chúng là bước tiến.
4. Nhấn **R1** trong chế độ WALK và kiểm tra kẹp mở ra.

**Muốn điều khiển tay trở lại:** từ WALK, nhấn **MODE một lần** để về XYZ (2 tiếng bíp), thả nút và đưa cần về giữa rồi điều khiển tay. START không phải nút chuyển qua lại: trong XYZ của bài carry, nó đưa tay về HOME rồi chuyển sang WALK. Ở WALK, các cần không dùng để di chuyển tay.

**Chỉ chuyển sang thu dữ liệu khi các nút hoạt động đúng và robot đi bám vạch.** Nếu nút không phản hồi hoặc robot đi lệch hướng, dừng lại xử lý trước khi thu.

**Thông số bước đi.** Mọi dataset carry (`spiderpi_carry_<tên>`) dùng bước đi đã hiệu chỉnh trên robot của môn học:

- bước tiến 51 mm, quay 10°;
- xoay phải 2,5° sau bước tiến 2, 5 và 8, để bù độ trôi trái khoảng 1,1° mỗi bước.

Nếu bước dài hoặc độ trôi khác, chỉnh `KIT5_GAIT_STRIDE_MM` hoặc `KIT5_GAIT_FORWARD_TRIM_DEG` (và `..._EVERY`, `..._FIRST`), dừng rồi mở lại phiên kiểm tra tay cầm ở trên để áp dụng rồi kiểm tra lại. Giữ đúng giá trị đó cho cả lúc thu **và** lúc đánh giá. Thông số bước đi được lưu trong dataset và checkpoint (setup contract). Nếu không khớp, lệnh sẽ dừng.

## 5. Điều khiển tay cầm

Tập trước trong phiên kiểm tra tay cầm, giữ terminal PC mở. Lúc thu dùng đúng các nút này.

| Chế độ | Nút | Tác dụng |
|---|---|---|
| READY | START | Kiểm tra tay ở HOME, bắt đầu ghi ở chế độ ARM |
| ARM | Cần, D-pad, R2 | Vươn tới khối và đóng kẹp (giữ L1 = chậm) |
| ARM | START | Tay về HOME vẫn giữ kẹp, chuyển sang LEGS (1 tiếng bíp) |
| LEGS | D-pad lên (giữ) | Đi tiến, 51 mm mỗi bước |
| LEGS | Cần phải sang trái / phải | Quay 10° (giữ L1: bước bằng 1/4) |
| LEGS | R1 | Mở kẹp, khối rơi |
| Bất kỳ | SELECT / X / giữ B 0,5 s | Lưu lượt / thu lại lượt / dừng phiên |

START và R1 là các chuyển động tay ngắn đã lập trình sẵn. Lúc chạy robot, guard dùng đúng các chuyển động này (mục 12).

## 6. Thu dữ liệu

**Trước khi chạy lệnh thu, phải hoàn thành kiểm tra tay cầm và đi 9 bước ở mục 4.**

Chọn tên dataset dạng `spiderpi_carry_<tên>`, ví dụ `spiderpi_carry_team1`, và dùng đúng tên đó cho mọi phiên:

```bash
KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_team1 bash scripts/06_record.sh 10
```

- Mỗi lần chạy thu 10 lượt và ghi nối vào cùng dataset. Model của môn học dùng 39 lượt được chọn từ 50 lượt thu ban đầu: 34 train và 5 validation.
- READY hiện dòng của `eval/recording_plan_carry.csv` cho lượt kế tiếp: khối đỏ và xanh lá xen kẽ, đặt thẳng, ở tâm ô.
- Sau mỗi phiên, script kiểm tra các lượt mới (`tools/check_walk_dataset.py`) và thêm một dòng vào `evidence/03_recording/sessions.csv`.

**Quy tắc lái.** Các quy tắc này giúp các lượt mẫu đồng nhất:

- Giữ D-pad lên liên tục, không ngắt quãng.
- Chỉnh cuối: tối đa một lần quay 10° và một bước thêm. Không bước ngang, không dùng nút nhỏ (L1).
- Bấm R1 ngay khi khối ở trên cốc, rồi SELECT.
- Đặt lại: robot ở vạch xuất phát, khối ở tâm ô, tay ở HOME, cốc ở cuối vạch.
- Mặc định build dùng mọi lượt đã lưu. Xem lại chất lượng và dùng `KIT5_CARRY_KEEP` để chọn lượt trước khi build nếu cần. Không áp dụng chỉ số dữ liệu mẫu cho lượt thu mới.

**Giữa các phiên** (pin, nhiệt servo), đỡ thân và tay, rồi chạy:

```bash
bash scripts/00_rest.sh rest      # 23 servo nhả lực; sau đó: bash scripts/00_rest.sh wake
```

Sau khi nghỉ hoặc bị va, kiểm tra mỗi chân khớp với chân đối xứng trước khi thu tiếp. Một servo chân bị trượt sẽ làm đổi dáng đi.

## 7. Xem lại các lượt

Sau mỗi phiên, xem các lượt mới bằng trình xem của LeRobot và đọc kết quả kiểm tra tự động:

```bash
lerobot-dataset-viz --repo-id local/spiderpi_carry_team1 --root data/spiderpi_carry_team1 --episode-index 0
```

Kiểm tra camera tay thấy khối khi tiếp cận, robot đi không dừng lâu, và khối được thả trên cốc. Dataset của môn học để tham khảo: 39 lượt, 16 356 frame ở 15 fps, mỗi lượt 22,6–35,9 s, 19 khối đỏ và 20 khối xanh lá, lượt nào cũng xuất phát ở vạch và hướng thẳng.

## 8. Tạo dataset train

Đặt tên dataset một lần trong terminal; `build`, `train` và `select` đều đọc biến này:

```bash
export KIT5_CARRY_RAW=spiderpi_carry_team1
bash scripts/10_carry_pipeline.sh build
# -> data/spiderpi_carry_team1_intent_nogaitstate (LeRobot v3.0, mọi lượt đã thu)
```

Lệnh này chạy hai tool trên mọi lượt đã thu:

1. `tools/relabel_carry.py --keep-wait-s 1.0`:
   - lúc đi, frame không có nút được gán lệnh kế tiếp của người lái (nhãn ý định);
   - các đoạn chờ (gắp → START, HOME → bước đầu, dừng → R1) được cắt còn 1 s;
   - đuôi lượt được cắt sau khi kẹp mở 1 s.

   Lệnh tay, trạng thái và ảnh giữ nguyên. Lý do: loss L1 của ACT học theo trung vị, nên frame đứng chờ dạy model "đứng yên".
2. `tools/mask_gait_state.py` đặt 3 kênh chân của state về 0. Lúc đánh giá cũng đưa 0 vào (`--zero-gait-state`). Lý do: policy thấy các kênh này đã chép trạng thái chân của chính nó và đứng im.

**Chia train / val.** Mặc định LeRobot giữ 20 % lượt cuối làm val (`EVAL_SPLIT` trong `config.env`). Muốn tự chọn, liệt kê khoảng 5 lượt rải đều các phiên trước khi `train`:

```bash
export KIT5_VAL_HOLD_OUT=1,7,12     # ví dụ: chỉ chọn chỉ số có trong dataset sau lọc của bạn
```

## 9. Train ACT

```bash
bash scripts/10_carry_pipeline.sh train --steps=40000 --policy.device=cuda   # KIT5_CARRY_RAW vẫn đang đặt
```

Hai cờ này là giá trị mặc định: đổi `--steps` để train ngắn hơn (ví dụ `--steps=10000` để chạy thử cả quy trình), dùng `--policy.device=cpu` khi PC không có GPU NVIDIA (chậm hơn nhiều). Các cờ `lerobot-train` khác được chuyển tiếp, ví dụ `--batch_size=4` nếu GPU hết bộ nhớ.

Mỗi run có tên kèm ngày giờ, ví dụ `act_spiderpi_carry_20261129_1430`, nên train nhiều lần trong ngày không trùng; tên mới nhất được giữ trong `outputs/train/latest_carry_run.txt` và `select` dùng tên này nếu không chỉ định. Tự đặt tên: `train act_spiderpi_<tên> --steps=...`.

**Cấu hình.** ACT trong LeRobot 0.6.2:

- ResNet18 (ImageNet), dim 512, 4 lớp encoder / 1 lớp decoder, VAE latent 32, trọng số KL 10;
- chunk 100, `n_action_steps` 20;
- 40 000 bước, batch 8, lr 1e-5, weight decay 1e-4, seed 1000;
- lưu checkpoint mỗi 5 000 bước (8 checkpoint).

**Kết quả ghi ra.**

- `outputs/train/<run>/`: checkpoint, `train.log`, `curves.png`;
- `evidence/04_dataset/split_<run>.csv`: lượt nào là train, lượt nào là val;
- `evidence/05_training/<run>_input.json`: dataset và setup mà lần train gắn với.

Môn học chia 34 lượt train (14 242 frame) và 5 lượt val (2 114 frame). Ở bước 25 000: loss train 0,058, loss val 0,123; loss val gần như phẳng từ khoảng bước 15 000.

## 10. Chọn checkpoint offline

```bash
bash scripts/10_carry_pipeline.sh select           # run mới nhất; KIT5_CARRY_RAW vẫn đang đặt; không có GPU: KIT5_SELECT_DEVICE=cpu
```

Mỗi checkpoint được chấm với 6 kiểu suy luận trên các lượt val:

- `te`: temporal ensembling;
- `chunk1`, `chunk5`, `chunk10`, `chunk20`: hàng đợi hành động có độ dài tương ứng;
- `tegrasp5`: temporal ensembling khi gắp, sau đó hàng đợi 5 bước.

Các cổng kiểm tra:

- tư thế gắp;
- thời điểm đóng kẹp;
- hướng đi;
- không có lệnh nguy hiểm.

Kết quả nằm trong `evidence/07_offline/<run>_select/`, ví dụ `carry_20261129_1430_select/` (`ranking.csv`, và `selection.json` kèm sha256 của checkpoint); lựa chọn mới nhất là mặc định của `11_carry_eval.sh`. Ở lần chạy của môn học, chỉ `025000` với `chunk10` qua đủ 5/5 cổng; các cặp còn lại qua 4/5.

## 11. Đánh giá trên robot

Dựng đường chạy như lúc thu. Kiểm tra selection và HOME trước; lệnh này không làm robot cử động:

```bash
bash scripts/11_carry_eval.sh verify
bash scripts/11_carry_eval.sh demo --10          # 10 lượt; chỉ demo = 1 lượt
```

Policy chỉ nhìn camera, nên mỗi lượt khối màu nào là do bạn chọn.

- Mỗi lượt mở đầu bằng `TRIAL 01 / 10   DEMO` và chờ Enter (q = dừng phiên); `▶ START` hiện ngày giờ. Giữ B 0,5 s để dừng robot; lượt đó tính là thất bại. `demo --dry` tập dượt màn hình mà không dùng robot.
- Sau mỗi lượt trả lời `t` = thành công (khối nằm trong cốc, không ai chạm vào robot hay khối) hoặc `f` = thất bại, rồi màu khối đã dùng (`r` = đỏ / `g` = xanh lá); tiếp theo là một dòng tiến độ với tổng số lượt thành công.
- Hết phiên, terminal in `SUMMARY  YYYY-MM-DD`: mỗi lượt một dòng (màu, true/false, thời gian), tỷ lệ thành công tổng và theo màu, thời gian trung bình của các lượt thành công (mỗi dòng tối đa 64 cột).
- Mỗi phiên có thư mục riêng `evidence/06_eval/demo_YYYYMMDD_HHMMSS/`: `trials.csv`, `summary.txt` và một thư mục trace cho mỗi lượt.
- Model khác: `KIT5_CARRY_SELECTION=evidence/07_offline/<run>_select/selection.json bash scripts/11_carry_eval.sh demo --10`.
- `robot RED` / `robot GREEN` chạy các layout cố định đỏ / xanh trong `eval/layouts_carry.csv`, khi cần lặp lại đúng một cảnh.

**Cấu hình đã đánh giá** (mặc định của `11_carry_eval.sh`; chỉ đổi khi làm thí nghiệm bỏ bớt có ghi tên):

| Thiết lập | Giá trị | Biến |
|---|---|---|
| Kiểu suy luận | `tegrasp5` (hệ số TE 0,01 khi gắp, sau đó hàng đợi 5 bước) | đối số thứ hai |
| Khoá gắp | bật: khi ACT xin đóng, giữ tay tại chỗ và đóng hẳn | `KIT5_CARRY_GRASP_LATCH=1` |
| Thả dự phòng | mở kẹp nếu policy đứng yên 4 s sau khi đi | `KIT5_CARRY_RELEASE_FALLBACK_S=4` |
| Cú quay cuối | lệnh quay đến giữa một bước vẫn được thực hiện, đúng 10° như policy xin | `KIT5_CARRY_RETAIN_FINAL_TURN=1`, `KIT5_CARRY_FINAL_TURN_FINE=0` |
| Ngưỡng ghi lệnh tay | giữ lệnh tay cho đến khi đổi đủ 2 xung | `KIT5_CARRY_WRITE_DEADBAND=2` |
| Host ghi servo | chỉ ghi servo có đích thay đổi (`--write-changed-joints`) | `KIT5_HOST_WRITE_CHANGED=1` |
| Căn gắp (grasp align) | tắt (chỉ dùng làm thí nghiệm) | `KIT5_CARRY_GRASP_ALIGN=0` |
| Tuổi frame tối đa | 1,5 s | `KIT5_MAX_OBS_AGE_S` |

Lúc thu dữ liệu luôn ghi đủ 5 servo. `06_record.sh` sẽ dừng host rollout (loại chỉ ghi servo thay đổi) trước khi thu.

## 12. Phần model học và phần luật

| ACT quyết định (học) | Luật hoặc tầng thấp quyết định |
|---|---|
| Quỹ đạo vươn tay và thời điểm đóng kẹp | Khoá gắp: đóng hẳn khi ACT xin đóng |
| Đi tiến, quay, dừng | Tay về HOME sau khi gắp chắc, mở kẹp khi thả (cùng chuyển động với START / R1) |
| Thả khối ở 5/10 lượt | Khoá chân cho đến khi tay ở HOME và đang giữ khối |
| | Lệnh quay đến giữa một bước vẫn được thực hiện (dùng ở 8/10 lượt) |
| | Thả dự phòng sau 4 s đứng yên (5/10 lượt) |
| | Bước đi của hãng: bước 51 mm, quay 10°, bù 2,5° sau bước 2, 5, 8 |
| | Host chỉ ghi servo có đích thay đổi (ngưỡng 2 xung) |

## 13. Kết quả tham chiếu và ghi chú trung thực

Robot của môn học, ngày 26/11/2026, checkpoint `025000`, `tegrasp5`:

| Lượt | Biến thể | Cú quay cuối | Thả bởi | Kết quả |
|---|---|---|---|---|
| 1–3 | Chuẩn: đỏ, xanh lá, đỏ | 10°, 10°, không | dự phòng, policy, policy | 3 thành công |
| 4–6 | Chuẩn: xanh lá, đỏ, xanh lá | 10° × 3 | dự phòng × 3 | 3 thành công |
| 7 | Khối ở xa trong ô | 10° | policy | thành công |
| 8 | Đèn sáng mạnh | không | policy | thành công, sát thành cốc |
| 9 | Robot lệch trái vạch 1 cm | 10° | policy | thành công |
| 10 | Quai cốc quay sang phải | 10° | dự phòng | thành công |

Tổng: 10/10, mọi lần gắp đều thành công ngay lần đầu.

Cấu hình chạy robot được hoàn thiện với cùng checkpoint:

| Bước (checkpoint 025000) | Thay đổi | Kết quả trên robot |
|---|---|---|
| Ban đầu (25/11) | Guard: khoá gắp, khoá chân khi gắp, thả dự phòng sau 4 s | 4/5: một lần gắp trượt; vai bị chùng lúc đóng kẹp |
| + sửa host (26/11) | Host chỉ ghi servo có đích thay đổi | 8/8 lần gắp; thả chưa tới tâm cốc |
| + sửa cú quay (26/11) | Cú quay cuối đúng 10° như policy xin | 12/12, gồm 10 lượt đánh giá |

Đọc kết quả với các giới hạn sau:

- **Val được dùng để chọn checkpoint**, nên điểm offline là lạc quan. Kiểm chứng độc lập là các lượt trên robot.
- **Cấu hình chạy robot được chỉnh trên robot**, ở cùng hai layout dùng để đánh giá (kiểu suy luận, cỡ cú quay, sửa host). Vì vậy 10/10 là kết quả của cấu hình đã chỉnh, không phải phép thử mù.
- **Thống kê chuẩn hoá tính cả 5 lượt val** (mặc định của LeRobot).
- **Dữ liệu hẹp:** robot luôn xuất phát ở vạch, khối luôn thẳng ở tâm ô, chỉ đổi màu. Khối xoay nằm ngoài dữ liệu.
- **Train lại không ra đúng cùng trọng số** (cuDNN không tất định). So sánh bằng loss val, cổng offline và tỉ lệ thành công trên robot, không bằng sha256.
- **Các lỗi còn lại**, chưa lỗi nào làm hỏng lượt:
  - robot trôi trái và cú quay 10° cuối bù lại;
  - sau cú quay, policy không bao giờ thêm bước, nên khối rơi sát thành gần của cốc;
  - một nửa số lần thả vẫn cần luật dự phòng.

## 14. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `Pi ... not reachable` | Robot đã bật (Pi khởi động khoảng 40 s). Dây LAN: cắm dây rồi chạy `bash kit5_arm_act/scripts/00_find_pi.sh`; nếu vừa cắm lại adapter: `nmcli connection up kit5-pi-direct`. Wi-Fi: PC đã vào hotspot của robot, rồi chạy `bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1` |
| `config.env and measured task_home.json differ` | Chạy lại `bash kit5_arm_act/scripts/03_home.sh --default`, hoặc sửa `HOME_PULSES` trong `carry.env` cho khớp `calibration/carry_home.json` |
| `Existing host has another HOME/stance/configuration` | `bash scripts/04_start_host.sh --stop` rồi chạy lại lệnh |
| `Wrong feature order or shape: action` | Venv đang lấy plugin từ checkout khác: chạy lại `00_setup_pc.sh` từ checkout này |
| Setup contract không khớp khi thu hoặc đánh giá | Bước đi, HOME, camera hoặc FPS khác dataset/checkpoint: dùng đúng giá trị cũ, hoặc thu dataset mới |
| `Another recording is already running` | Dừng phiên thu kia bằng B (mỗi host chỉ một phiên thu) |
| Robot đi lệch sau khi nghỉ | Kiểm tra horn và servo chân so với chân đối xứng; đo lại độ trôi qua 9 bước |

Nguồn chương trình và cách tái lập pipeline 50 → 39 lượt: [Reference reproduction](REFERENCE_REPRODUCTION.md).
