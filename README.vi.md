# SpiderPi Pro Imitation Learning

[English](README.md)

Học thao tác gắp và đặt vật kết hợp di chuyển trên Hiwonder SpiderPi Pro bằng các lượt điều khiển mẫu (teleoperated demonstrations) và [LeRobot](https://github.com/huggingface/lerobot). README này hướng dẫn từ cài đặt mới đến tự thu dữ liệu, train policy ACT và đánh giá trên robot thực.

**Nhiệm vụ:** Gắp khối, đưa tay về tư thế mang, đi dọc vạch và đặt khối vào cốc.

**Quy trình:** Cài đặt → Kết nối → Hiệu chuẩn → Teleoperation → Thu dữ liệu → Chuẩn bị dataset → Train ACT → Chọn checkpoint → Triển khai và đánh giá.

Không cần model đã train sẵn. Dataset, checkpoint và file hiệu chuẩn đo thực tế được tạo trên máy của bạn, không có sẵn trong repository.

## Mục lục

0. [Trước khi bắt đầu](#0-trước-khi-bắt-đầu)
1. [Cài PC](#1-cài-pc)
2. [Kết nối qua Wi-Fi (mặc định)](#2-kết-nối-qua-wi-fi-mặc-định)
3. [Chuẩn bị robot: deploy, hiệu chuẩn, HOME](#3-chuẩn-bị-robot-deploy-hiệu-chuẩn-home)
4. [HOME carry và boot pad](#4-home-carry-và-boot-pad)
5. [Điều khiển tay cầm](#5-điều-khiển-tay-cầm)
6. [Thu dữ liệu](#6-thu-dữ-liệu)
7. [Xem lại các lượt](#7-xem-lại-các-lượt)
8. [Tạo dataset train](#8-tạo-dataset-train)
9. [Train ACT](#9-train-act)
10. [Chọn checkpoint offline](#10-chọn-checkpoint-offline)
11. [Đánh giá trên robot](#11-đánh-giá-trên-robot)
12. [Kiến trúc policy và thực thi](#12-kiến-trúc-policy-và-thực-thi)
13. [Đánh giá policy do bạn train](#13-đánh-giá-policy-do-bạn-train)
14. [Xử lý sự cố](#14-xử-lý-sự-cố)
15. [Cấu trúc repository](#15-cấu-trúc-repository)
16. [Giấy phép](#16-giấy-phép)

## 0. Trước khi bắt đầu

- **Robot.** SpiderPi Pro (18 servo chân, tay 5 bậc tự do là servo 21–25) chạy image Raspberry Pi và SDK của hãng. User mặc định `pi`; SDK ở `/home/pi/spiderpi/spiderpi_sdk/common_sdk`. Cần thêm camera tay và đầu thu tay cầm USB của hãng cắm vào Pi.
- **PC.** Ubuntu, khuyến nghị GPU NVIDIA để train ACT, card hoặc USB Wi-Fi, và Internet để cài đặt. CPU có thể chạy test và suy luận chậm hơn. Wi-Fi qua hotspot robot là cách kết nối mặc định trong README; Ethernet là tùy chọn.
- **Đường chạy.** Sàn phẳng, vạch băng keo đen dài khoảng 60 cm, vạch xuất phát, ô 5 × 5 cm ở đầu đường để đặt khối, và cốc ở cuối vạch. Giữ ánh sáng và vị trí cốc như nhau trong suốt quá trình.
- **Tuỳ chọn.** Máy chủ GPU truy cập được qua SSH, cho `train start`.

**Bố trí nhiệm vụ.** Dùng khối 4 cm (đỏ hoặc xanh lá), đặt thẳng ở tâm ô đã đánh dấu. Robot xuất phát trên vạch, hướng về cốc. Một lượt thành công khi khối vào cốc trong 120 s và không có người can thiệp. Giữ vùng hoạt động của robot thông thoáng.

> [!NOTE]
> Các code block có nút copy dành cho luồng chính Wi-Fi / train cục bộ. Chạy từng block trong đúng terminal PC hoặc Pi. Lệnh inline và liên kết tùy chọn là phương án thay thế, không phải bước bắt buộc bổ sung. Dừng và xử lý lỗi trước khi tiếp tục. Không copy placeholder cấu hình mà chưa thay giá trị.

> [!WARNING]
> Robot thực sẽ chuyển động. Giữ tay và vật cản ngoài vùng hoạt động, đỡ tay/thân trước khi nhả lực servo và luôn sẵn sàng nút dừng trên tay cầm. Không tiếp tục khi hiệu chuẩn hoặc kiểm tra setup thất bại.

## 1. Cài PC

**Lấy mã nguồn.** Cài công cụ hệ thống, rồi clone repository này:

```bash
sudo apt install git openssh-client rsync network-manager iproute2 ffmpeg
git clone https://github.com/SangHuynhVan272/spiderpi-pro-imitation-learning.git
cd spiderpi-pro-imitation-learning
```

Các lệnh ở mục 1–3 chạy từ thư mục này. Từ mục 4 trở đi, lệnh carry chạy trong `kit5_walk_act` (mỗi mục có ghi).

**Môi trường Python (conda).** Cài [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) nếu máy chưa có. Sau đó tạo một môi trường riêng cho dự án này và chạy script cài đặt trong đó:

```bash
conda create -y -n spiderpi python=3.12
conda activate spiderpi
bash kit5_arm_act/scripts/00_setup_pc.sh
```

> [!NOTE]
> Nếu PC không có GPU NVIDIA, thay lệnh setup trên bằng `TORCH_BACKEND=cpu bash kit5_arm_act/scripts/00_setup_pc.sh`. Không chạy cả hai cách.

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

Sửa `kit5_arm_act/config.env` nếu cần. Bước 2 thiết lập `PI_HOST` và dò `CAMERA_INDEX`; kiểm tra camera thủ công nếu có nhiều thiết bị (`ls /dev/video*` trên Pi). `PI_MAC` chỉ cần khi tìm Pi bằng MAC Ethernet (LAN tùy chọn). Nếu train trên máy chủ, đặt thêm `TRAIN_HOST`, `TRAIN_PY` và `TRAIN_GPU`; máy chủ cần cùng môi trường (clone và chạy đúng ba lệnh conda ở trên máy chủ, rồi đặt `TRAIN_PY` là `bin/python` của môi trường đó). Giữ `TRAIN_BATCH="8"`. Sau đó kiểm tra phía PC; bước này chạy được khi robot đang tắt:

```bash
bash kit5_arm_act/scripts/00_doctor.sh
```

Mọi script đều đọc `kit5_arm_act/config.env`. Các script walk/carry đọc thêm `kit5_walk_act/walk.env`, và khi có `KIT5_TASK=carry` thì đọc thêm `kit5_walk_act/carry.env`.

> [!NOTE]
> Báo cáo doctor có thể báo thiếu calibration/HOME trước Bước 3; điều này bình thường khi mới clone. Xử lý lỗi import/cấu hình ngay và hoàn tất hiệu chuẩn trước khi thu.

**Kiểm tra mã nguồn public và test không cần phần cứng (thư mục gốc):**

```bash
python tools/check_public.py
python -m pytest -q
```

Hoàn tất cài đặt và test khi PC còn kết nối Internet, trước khi vào hotspot robot.

## 2. Kết nối qua Wi-Fi (mặc định)

PC kết nối trực tiếp vào hotspot Raspberry Pi. ZeroMQ truyền dữ liệu robot và command; SSH dùng để cài đặt và quản lý. Không cần router ngoài, ROS hay rosbridge.

### 2.1 Kết nối vào hotspot có sẵn của robot

1. Bật SpiderPi Pro và chờ khoảng 40 giây để Pi khởi động.
2. Trên Ubuntu PC, mở menu Wi-Fi và kết nối mạng robot `HW-xxxxxxxx` (phần cuối tùy robot).
3. Nhập mật khẩu Wi-Fi hiện tại của robot (ví dụ `hiwonder` nếu vẫn dùng mật khẩu xuất xưởng). Mật khẩu đăng nhập SSH của Pi là riêng.
4. Mở Terminal trên PC và SSH vào Pi. Dùng `ssh pi@192.168.149.1` nếu đây là IP hiện tại; nếu khác, dùng địa chỉ trong cấu hình mạng hiện có của robot.

Phiên SSH chính là terminal trên Pi. Không cần màn hình, bàn phím riêng hay dây LAN để cấu hình nếu hotspot hiện tại hoạt động.

### 2.2 Cố định hotspot trên Pi (một lần mỗi robot)

Đây là cấu hình Wi-Fi trong [hướng dẫn carry gốc](docs/CARRY_GUIDE.vi.md#2-mạng-và-ssh). Dịch vụ `wifi.service` của hãng có thể tạo lại hotspot khi khởi động, làm thay đổi bảo mật, kênh hoặc IP. Giữ profile hotspot và mật khẩu hiện có, đồng thời cố định địa chỉ và các thiết lập. Nếu robot đã được cấu hình như vậy, bỏ qua mục này.

> [!IMPORTANT]
> Chạy các block dưới đây **trong phiên SSH trên Pi**, không chạy trên Ubuntu PC. Chuẩn bị cách khôi phục nếu Wi-Fi mất kết nối. Lệnh chọn profile bên dưới lấy profile wireless đầu tiên; kiểm tra đó đúng là hotspot robot. Nếu profile không tồn tại hoặc không đúng, dừng lại, không sửa nhầm mạng khác.

Tắt dịch vụ khởi động hotspot của hãng, xác định profile hiện có và kiểm tra mật khẩu:

```bash
# Trên Pi
sudo systemctl disable wifi.service
C=$(nmcli -t -f NAME,TYPE con show | awk -F: '$2=="802-11-wireless"{print $1; exit}')
sudo nmcli -s -g 802-11-wireless-security.psk con show "$C"   # trống thì thêm: wifi-sec.psk '<mật khẩu>'
```

Lệnh kiểm tra hiển thị mật khẩu hiện có tại terminal; không chia sẻ output. Nếu mật khẩu trống, đặt mật khẩu WPA2 trước khi tiếp tục: dùng `sudo nmcli con modify "$C" wifi-sec.psk '<mật khẩu>'`, thay `<mật khẩu>` bằng mật khẩu bạn chọn. Nếu đã có mật khẩu hợp lệ thì giữ nguyên, không cần đổi chỉ để theo hướng dẫn.

Trong **cùng terminal trên Pi** (để biến `C` còn tồn tại), áp dụng đúng cấu hình hotspot cố định gốc:

```bash
sudo nmcli con modify "$C" 802-11-wireless.mode ap ipv4.method shared ipv4.addresses 192.168.149.1/24 \
  wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp \
  wifi.band bg wifi.channel 11 wifi.powersave 2 connection.autoconnect yes
```

Chỉ kích hoạt profile khi lệnh cấu hình thành công:

```bash
sudo nmcli con up "$C"          # Wi-Fi rớt khoảng 10 s rồi lên lại
```

Wi-Fi có thể ngắt khoảng 10 giây; kết nối lại `HW-xxxxxxxx` bằng mật khẩu hiện có. Sau bước này, địa chỉ hotspot Pi là `192.168.149.1`. Nếu kết nối không trở lại, dừng và khôi phục mạng robot trước khi tiếp tục.

### 2.3 Kết nối PC và tắt Wi-Fi power saving (một lần mỗi PC)

Quay lại **terminal PC**, tại thư mục gốc repo với môi trường `spiderpi` đã activate. Kết nối lại hotspot bằng menu Wi-Fi Ubuntu. Nếu muốn dùng Terminal, chạy `ip -br link` để xác định card Wi-Fi và dùng mẫu lệnh gốc `nmcli --ask dev wifi connect HW-xxxxxxxx ifname <wlx...>`. Thay SSID và tên card bằng giá trị thật trước khi chạy.

Tắt power saving và đặt độ ưu tiên tự kết nối cho profile robot trên PC. Mẫu lệnh gốc là `nmcli con modify HW-xxxxxxxx 802-11-wireless.powersave 2 connection.autoconnect-priority 10`. Thay `HW-xxxxxxxx` bằng tên profile kết nối đã lưu thực tế (thường là SSID). Không chạy nguyên placeholder.

### 2.4 Thiết lập xác thực SSH (một lần mỗi PC)

Nếu PC chưa có SSH key, tạo bằng `ssh-keygen -t ed25519`; không ghi đè key đã tồn tại. Cài public key theo địa chỉ Pi cố định:

```bash
ssh-copy-id pi@192.168.149.1
```

Kiểm tra xác thực bằng key thành công:

```bash
ssh -o BatchMode=yes pi@192.168.149.1 true
```

Không tiếp tục khi xác thực SSH chưa hoạt động. Nếu dùng user hoặc IP khác mặc định, cập nhật `PI_HOST` trong `kit5_arm_act/config.env` và thay địa chỉ tương ứng trong các lệnh.

### 2.5 Dò và kiểm tra Pi (mỗi phiên)

Bật robot, chờ khoảng 40 giây và kết nối lại PC vào hotspot. Từ thư mục gốc repository, chạy:

```bash
bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1
```

Script kiểm tra SSH, cập nhật `PI_HOST` và `CAMERA_INDEX` trong `config.env`, đồng thời thử đồng bộ đồng hồ Pi khi lệch PC quá 2 giây. Xử lý lỗi mạng, giờ và camera trước Bước 3. Chạy lại khi đổi kết nối mạng.

> [!NOTE]
> **Tùy chọn: Ethernet (LAN).** Dùng LAN thay cho Bước 2.1–2.5 nếu không có Wi-Fi hoặc cần kết nối độ trễ thấp hơn. Làm theo [hướng dẫn LAN và SSH gốc](docs/CARRY_GUIDE.vi.md#2-mạng-và-ssh), đặt `PI_MAC` trong `kit5_arm_act/config.env` và chạy `bash kit5_arm_act/scripts/00_find_pi.sh` sau khi xác thực SSH key hoạt động. Tiếp tục Bước 3. Với các lệnh phía sau có IP Pi cụ thể, thay `192.168.149.1` bằng địa chỉ LAN. Không chạy cả hai phương án.

> [!NOTE]
> Nếu nhiều robot cùng phòng, dùng các kênh 2,4 GHz khác nhau (1, 6 hoặc 11). Tắt auto-connect cho các mạng Wi-Fi cạnh tranh trên PC. Hoàn tất cài đặt cần Internet trước khi kết nối hotspot. Để khôi phục dịch vụ khởi động hotspot của hãng, chạy `sudo systemctl enable wifi.service` trên Pi rồi reboot.

## 3. Chuẩn bị robot: deploy, hiệu chuẩn, HOME

Carry dùng lại môi trường Pi, file hiệu chuẩn và HOME đã đo của bài tay (arm task), nên làm các bước này trước. Chạy từ thư mục gốc của repo.

```bash
bash kit5_arm_act/scripts/01_deploy_pi.sh           # code vào ~/kit5 trên Pi, venv có pyzmq + pygame
```

```bash
bash kit5_arm_act/scripts/02_kit_check.sh           # SDK, dịch vụ của hãng, servo 21-25, camera, pin (không cử động)
```

```bash
bash kit5_arm_act/scripts/03_calibrate.sh           # ĐỠ TAY: servo nhả lực, đưa từng khớp hết tầm
```

```bash
bash kit5_arm_act/scripts/03_home.sh --set          # xem camera, đặt tay, Enter lưu HOME đã đo
```

```bash
bash kit5_arm_act/scripts/01_vendor_mode.sh --boot-kit5   # một lần: Pi khởi động vào pad KIT5 thay cho chương trình của hãng
```

- `03_calibrate.sh` ghi `kit5_arm_act/calibration/<ROBOT_ID>.json`.
- `03_home.sh --set` ghi `kit5_arm_act/calibration/task_home.json`, rồi đặt `HOME_PULSES` và `HOME_VERIFIED="true"` trong `config.env`.
- Trước khi chạy `--boot-kit5`, mỗi phiên script sẽ tạm dừng chương trình pad của hãng. `sudo` trên Pi có thể hỏi mật khẩu.
- `--boot-kit5` tắt khởi động cùng máy của dịch vụ `joystick`/`spiderpi` của hãng nhưng không xoá chúng; `--boot-vendor` bật lại. Bước 4 thay boot pad của bài tay bằng boot pad carry.

> [!IMPORTANT]
> Kiểm tra SDK, camera, ID servo và pin trước hiệu chuẩn. Đỡ tay khi nhả lực. Chỉ tiếp tục sau khi đã lưu hiệu chuẩn và HOME đo thực tế; không dùng file hiệu chuẩn của robot khác.

## 4. HOME carry và boot pad

Từ đây mọi lệnh chạy trong `kit5_walk_act/`.

```bash
cd kit5_walk_act
bash scripts/01_deploy_pi.sh                        # code walk/carry vào ~/kit5walk (không đụng ~/kit5)
```

**HOME carry.** Tư thế mang giữ khối khi đi và nhìn xuống ô đặt khối. Bật host với HOME của bài tay. Sau đó `carry_set_home.py` đưa tay tới tư thế đích, lấy trung bình phản hồi servo trong 1 s rồi lưu. Tool từ chối tư thế bị chùng quá 20 xung hoặc không phải tư thế XYZ ổn định. Tool cũng lưu một ảnh camera vào `evidence/carry/`.

> [!WARNING]
> Chọn tư thế carry an toàn trong giới hạn khớp đã đo trước khi bắt đầu. Giá trị `499,470,60,240,111` trong `carry.env` chỉ là ví dụ ban đầu, không phải hiệu chuẩn chung. Lệnh này sẽ di chuyển tay; giữ vùng làm việc thông thoáng.

```bash
bash scripts/04_start_host.sh --bg
```

Dùng lệnh gốc dưới đây với tư thế ví dụ chỉ khi nằm trong giới hạn đã hiệu chuẩn và phù hợp robot của bạn. Nếu không, thay năm giá trị (base, shoulder, elbow, wrist, gripper) bằng tư thế an toàn của bạn trước khi chạy. Với LAN hoặc IP Pi khác, thay IP. Nếu đã đổi `ROBOT_ID` mặc định, thêm `--robot-id` với ID thực tế.

```bash
python tools/carry_set_home.py --ip 192.168.149.1 --goal 499,470,60,240,111
```

Sau khi tool kết thúc (kể cả lỗi), dừng host:

```bash
bash scripts/04_start_host.sh --stop
```

Xem ảnh đã lưu. Ảnh phải thấy ô đặt khối và kẹp phải đang mở. Nếu chưa đạt, chỉnh `--goal` rồi chạy lại. Sau đó chép tư thế đã lưu vào `HOME_PULSES` trong `carry.env`; script từ chối nếu hai giá trị khác nhau. Chép code và HOME carry lên Pi, rồi cài boot pad carry:

```bash
KIT5_TASK=carry bash scripts/01_deploy_pi.sh        # chép thêm calibration/carry_home.json
KIT5_TASK=carry bash scripts/02_boot_pad.sh --walk  # boot pad: XYZ khi khởi động, START -> HOME giữ kẹp -> WALK
bash scripts/02_boot_pad.sh --status
```

**Bước đi.** Cấu hình carry cung cấp các giá trị bước đi ban đầu sau đây; hãy đo và kiểm tra trên robot của bạn:

- bước tiến 51 mm, quay 10°;
- xoay phải 2,5° sau bước tiến 2, 5 và 8, để bù độ trôi khi đi thẳng; điều chỉnh theo robot của bạn.

Kiểm tra robot của bạn bằng boot pad trước khi thu: giữ D-pad lên 9 bước dọc vạch. Nếu bước dài hoặc độ trôi khác, đặt `KIT5_GAIT_STRIDE_MM` hoặc `KIT5_GAIT_FORWARD_TRIM_DEG` (và `..._EVERY`, `..._FIRST`) cho cả lúc thu **và** lúc đánh giá. Thông số bước đi được lưu trong dataset và checkpoint (setup contract). Nếu không khớp, lệnh sẽ dừng.

> [!IMPORTANT]
> Không thu dữ liệu khi camera chưa thấy ô, HOME carry chưa khớp file đo, hoặc robot chưa đi an toàn dọc vạch. Nếu đổi gait hoặc HOME sau khi thu, thu dataset phù hợp thay vì bỏ qua setup contract.

## 5. Điều khiển tay cầm

Tập trước bằng boot pad, không cần PC. Lúc thu dùng đúng các nút này.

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

Chọn tên dataset dạng `spiderpi_carry_<tên>`, ví dụ `spiderpi_carry_team1`, và dùng đúng tên đó cho mọi phiên:

```bash
KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_team1 bash scripts/06_record.sh 10
```

- Mỗi lần chạy thu 10 lượt và ghi nối vào cùng dataset. Lặp lại lệnh qua số phiên cần thiết; tự chọn số lượng và độ phủ demonstration phù hợp với nhiệm vụ.
- READY hiện dòng của `eval/recording_plan_carry.csv` cho lượt kế tiếp: khối đỏ và xanh lá xen kẽ, đặt thẳng, ở tâm ô.
- Sau mỗi phiên, script kiểm tra các lượt mới (`tools/check_walk_dataset.py`) và thêm một dòng vào `evidence/03_recording/sessions.csv`.

**Quy tắc lái.** Các quy tắc này giúp các lượt mẫu đồng nhất:

- Giữ D-pad lên liên tục, không ngắt quãng.
- Chỉnh cuối: tối đa một lần quay 10° và một bước thêm. Không bước ngang, không dùng nút nhỏ (L1).
- Bấm R1 ngay khi khối ở trên cốc, rồi SELECT.
- Đặt lại: robot ở vạch xuất phát, khối ở tâm ô, tay ở HOME, cốc ở cuối vạch.
- Mọi lượt đã lưu đều được dùng để train. Lượt hỏng hoặc sai thứ tự thì bấm X để thu lại trước khi lưu. Lượt có gắp lại vẫn giữ.

> [!WARNING]
> **Tùy chọn nghỉ giữa phiên.** Đỡ thân và tay trước khi chạy `bash scripts/00_rest.sh rest` (23 servo nhả lực). Khi sẵn sàng, chạy `bash scripts/00_rest.sh wake`.

Sau khi nghỉ hoặc bị va, kiểm tra mỗi chân khớp với chân đối xứng trước khi thu tiếp. Một servo chân bị trượt sẽ làm đổi dáng đi.

## 7. Xem lại các lượt

Sau mỗi phiên, xem các lượt mới bằng trình xem của LeRobot và đọc kết quả kiểm tra tự động:

```bash
lerobot-dataset-viz --repo-id local/spiderpi_carry_team1 --root data/spiderpi_carry_team1 --episode-index 0
```

Kiểm tra camera tay thấy khối khi tiếp cận, robot đi không dừng lâu, và khối được thả trên cốc.

## 8. Tạo dataset train

Đặt tên dataset một lần trong terminal; `build`, `train` và `select` đều đọc biến này:

```bash
export KIT5_CARRY_RAW=spiderpi_carry_team1
bash scripts/10_carry_pipeline.sh build
```

Dataset train được tạo: `data/spiderpi_carry_team1_intent_nogaitstate` (LeRobot v3.0).

Lệnh này chạy hai tool trên mọi lượt đã thu:

1. `tools/relabel_carry.py --keep-wait-s 1.0`:
   - lúc đi, frame không có nút được gán lệnh kế tiếp của người lái (nhãn ý định);
   - các đoạn chờ (gắp → START, HOME → bước đầu, dừng → R1) được cắt còn 1 s;
   - đuôi lượt được cắt sau khi kẹp mở 1 s.

   Lệnh tay, trạng thái và ảnh giữ nguyên. Lý do: loss L1 của ACT học theo trung vị, nên frame đứng chờ dạy model "đứng yên".
2. `tools/mask_gait_state.py` đặt 3 kênh chân của state về 0. Lúc đánh giá cũng đưa 0 vào (`--zero-gait-state`). Lý do: policy thấy các kênh này đã chép trạng thái chân của chính nó và đứng im.

**Chia train / val.** Mặc định LeRobot giữ 20 % lượt cuối làm val (`EVAL_SPLIT` trong `config.env`). Giữ cách chia mặc định trừ khi chủ động chọn tập validation riêng. Có thể đặt `KIT5_VAL_HOLD_OUT` thành danh sách chỉ số episode hợp lệ, khác nhau của dataset của bạn (ví dụ `export KIT5_VAL_HOLD_OUT=1,7,12` chỉ khi các chỉ số tồn tại). Chọn split trước khi train và giữ cố định khi chọn checkpoint.

## 9. Train ACT

```bash
bash scripts/10_carry_pipeline.sh train local act_spiderpi_carry   # KIT5_CARRY_RAW vẫn đang đặt
```

**Cấu hình.** ACT trong LeRobot 0.6.2:

- ResNet18 (ImageNet), dim 512, 4 lớp encoder / 1 lớp decoder, VAE latent 32, trọng số KL 10;
- chunk 100, `n_action_steps` 20;
- 40 000 bước, batch 8, lr 1e-5, weight decay 1e-4, seed 1000;
- lưu checkpoint mỗi 5 000 bước (8 checkpoint).

**Kết quả ghi ra.**

- `outputs/train/<policy>/`: checkpoint, `train.log`, `curves.png`;
- `evidence/04_dataset/split_<policy>.csv`: lượt nào là train, lượt nào là val;
- `evidence/05_training/<policy>_input.json`: dataset và setup mà lần train gắn với.

> [!NOTE]
> **Tùy chọn: máy chủ GPU.** Train local là mặc định. Để train trên server, đặt `TRAIN_HOST`, `TRAIN_PY`, `TRAIN_GPU` trong `config.env` và xem [hướng dẫn train từ xa](docs/CARRY_GUIDE.vi.md#9-train-act). Fetch checkpoint trước Bước 10. Không train cả local và remote với cùng tên run.

Chỉ tiếp tục sau khi training kết thúc thành công và có checkpoint cùng file split. Nếu mở terminal mới, activate môi trường, quay lại `kit5_walk_act/` và đặt lại `KIT5_CARRY_RAW` đúng dataset.

## 10. Chọn checkpoint offline

```bash
bash scripts/10_carry_pipeline.sh select act_spiderpi_carry   # KIT5_CARRY_RAW vẫn đang đặt; không có GPU: KIT5_SELECT_DEVICE=cpu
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

Kết quả nằm trong `evidence/07_offline/carry_select/` (`ranking.csv`, và `selection.json` kèm sha256 của checkpoint).

> [!IMPORTANT]
> Kiểm tra `ranking.csv` và `selection.json` trước triển khai. Nếu không qua gate offline hoặc selection chưa hoàn chỉnh, kiểm tra dataset, hiệu chuẩn và training; không bỏ qua gate.

## 11. Đánh giá trên robot

Dựng đường chạy như lúc thu. Kiểm tra selection và HOME trước; lệnh này không làm robot cử động:

```bash
bash scripts/11_carry_eval.sh verify
```

> [!IMPORTANT]
> Chỉ tiếp tục nếu verify thành công. Đặt lại robot và khối, dọn vùng chạy, luôn sẵn sàng nút dừng trên tay cầm trước khi thử robot thực.

```bash
bash scripts/11_carry_eval.sh demo
```

Mỗi lần gọi `demo` chạy một lượt. Chọn khối đỏ hoặc xanh lá và reset cùng bố trí trước mỗi lượt. Policy nhận camera và robot state; màu khối không được cấp dưới dạng nhãn riêng.

- Script in cảnh cần dựng và chờ Enter rồi robot mới chạy. Giữ B 0,5 s để dừng; lượt đó tính là thất bại.
- Sau lượt, trả lời một câu: `t` = thành công (khối nằm trong cốc, không ai chạm vào robot hay khối) hoặc `f` = thất bại. Lượt `demo` hỏi thêm màu khối (`r` = đỏ / `g` = xanh lá).
- Kết quả ghi vào `evidence/06_eval/demo_trials.csv` (các lượt DEMO01, DEMO02 …), kèm một thư mục trace cho mỗi lượt. Đếm số lượt thành công ở đây cho buổi demo trực tiếp.
- Với tên policy khác: `KIT5_CARRY_SELECTION=evidence/07_offline/<tên>_select/selection.json bash scripts/11_carry_eval.sh demo`.
- `robot RED` / `robot GREEN` chạy các layout cố định đỏ / xanh trong `eval/layouts_carry.csv`, khi cần lặp lại đúng một cảnh.

**Cấu hình rollout mặc định** (`11_carry_eval.sh`; ghi lại mọi thay đổi như một cấu hình riêng):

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

## 12. Kiến trúc policy và thực thi

Policy ACT chạy ở 15 Hz. Input gồm camera tay RGB 640×480 và state 8 chiều (5 khớp tay và 3 kênh gait được mask về 0). Output gồm 5 lệnh tay theo xung servo và 3 lệnh gait (vx, vy, wz); host chuyển lệnh gait thành bước đi của hãng. Policy kết hợp với execution guard và bộ điều khiển tầng thấp như sau:

| ACT quyết định (học) | Luật hoặc tầng thấp quyết định |
|---|---|
| Quỹ đạo vươn tay và thời điểm đóng kẹp | Khoá gắp: đóng hẳn khi ACT xin đóng |
| Đi tiến, quay, dừng | Tay về HOME sau khi gắp chắc, mở kẹp khi thả (cùng chuyển động với START / R1) |
| Yêu cầu mở kẹp để thả khối | Khoá chân cho đến khi tay ở HOME và đang giữ khối |
| | Lệnh quay đến giữa một bước vẫn được thực hiện |
| | Thả dự phòng sau 4 s đứng yên |
| | Bước đi của hãng: bước 51 mm, quay 10°, bù 2,5° sau bước 2, 5, 8 |
| | Host chỉ ghi servo có đích thay đổi (ngưỡng 2 xung) |

## 13. Đánh giá policy do bạn train

Lặp lại Bước 11 với số lượt phù hợp nhiệm vụ. Reset bố trí ở mỗi lượt, ghi thành công hoặc thất bại (kể cả lượt bị dừng) và giữ trace của từng lượt.

- Tiêu chí thành công: khối vào cốc trong 120 s mà không có người can thiệp.
- Tính tỷ lệ thành công bằng số lượt thành công chia tổng số lượt. Ghi failure mode và trường hợp cần release fallback.
- Ghi dataset, validation split, SHA checkpoint và cấu hình rollout để có thể tái lập đánh giá.
- Chọn checkpoint trên validation. Để đánh giá độc lập, khóa checkpoint, guard settings và protocol bố trí trước khi test; không dùng kết quả test để chọn hoặc tinh chỉnh.
- Setup giả định khối đặt thẳng ở tâm và robot xuất phát trên vạch; đánh giá bố trí khác riêng. Train lại không nhất thiết ra cùng trọng số (cuDNN có thể không tất định). Quy trình LeRobot mặc định tính normalisation trên cả episode validation.

Kết quả phụ thuộc hiệu chuẩn, demonstration, training, gait, ánh sáng và điều kiện triển khai. Hướng dẫn không yêu cầu hay đảm bảo một tỷ lệ thành công cố định.

## 14. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `Pi ... not reachable` | Robot đã bật (Pi khởi động khoảng 40 s). Wi-Fi: kết nối lại hotspot robot, kiểm tra SSH, rồi chạy `bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1` từ thư mục gốc. LAN tùy chọn: xem Note Bước 2. |
| `config.env and measured task_home.json differ` | Chạy `03_home.sh --capture` (bài tay), hoặc sửa `HOME_PULSES` trong `carry.env` cho khớp `calibration/carry_home.json` |
| `Existing host has another HOME/stance/configuration` | `bash scripts/04_start_host.sh --stop` rồi chạy lại lệnh |
| `Wrong feature order or shape: action` | Venv đang lấy plugin từ checkout khác: chạy lại `00_setup_pc.sh` từ checkout này |
| Setup contract không khớp khi thu hoặc đánh giá | Bước đi, HOME, camera hoặc FPS khác dataset/checkpoint: dùng đúng giá trị cũ, hoặc thu dataset mới |
| `Another recording is already running` | Dừng phiên thu kia bằng B (mỗi host chỉ một phiên thu) |
| Robot đi lệch sau khi nghỉ | Kiểm tra horn và servo chân so với chân đối xứng; đo lại độ trôi qua 9 bước |

## 15. Cấu trúc repository

| Thư mục | Nội dung |
|---|---|
| `plugins/lerobot_robot_spiderpi` | Plugin robot cho LeRobot: client trên PC, host trên Pi (servo tay, kênh chân, `--write-changed-joints`), setup contract |
| `plugins/lerobot_teleoperator_spiderpi` | Teleop tay cầm có IK cho tay và luồng pad của carry; bộ thu với trạng thái READY/SAVE/huỷ |
| `kit5_arm_act/` | Phần chuẩn bị dùng chung: venv PC, `config.env.example`, deploy lên Pi, hiệu chuẩn, HOME, host; chương trình Pi trong `pi/` |
| `kit5_walk_act/` | Bài carry: `carry.env`, script thu / train / chọn / đánh giá robot, carry guard, tool gán nhãn và che trạng thái, boot pad walk |
| `tests/`, `kit5_walk_act/tests/` | Test không cần phần cứng (không robot, GPU hay mạng) |
| `tools/check_public.py` | Kiểm tra trước khi chia sẻ: đường dẫn máy, địa chỉ, bí mật, file tài sản |

## 16. Giấy phép

Code dùng [giấy phép MIT](LICENSE); xem [thông báo bên thứ ba](THIRD_PARTY_NOTICES.md). Đây không phải package chính thức của Hiwonder.
