# SpiderPi Pro Imitation Learning

[English](README.md)

Học thao tác gắp và đặt vật kết hợp di chuyển trên Hiwonder SpiderPi Pro bằng các lượt điều khiển mẫu (teleoperated demonstrations) và [LeRobot](https://github.com/huggingface/lerobot). README này đi từ cài đặt đến thu dữ liệu, train policy ACT và đánh giá trên robot thật.

**Nhiệm vụ:** gắp khối, đưa tay về tư thế mang, đi dọc vạch và thả khối vào cốc.

**Quy trình:** Cài đặt → Kết nối → Hiệu chuẩn → Teleoperation → Thu dữ liệu → Tạo dataset → Train ACT → Chọn checkpoint → Đánh giá trên robot.

Repository không kèm model, dataset hay file hiệu chuẩn: bạn tự tạo chúng trên máy của mình.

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
13. [Báo cáo kết quả](#13-báo-cáo-kết-quả)
14. [Xử lý sự cố](#14-xử-lý-sự-cố)
15. [Cấu trúc repository](#15-cấu-trúc-repository)
16. [Giấy phép](#16-giấy-phép)

## 0. Trước khi bắt đầu

- **Robot.** SpiderPi Pro (18 servo chân, tay 5 bậc tự do là servo 21–25) chạy image Raspberry Pi và SDK của hãng. User `pi`, SDK ở `/home/pi/spiderpi/spiderpi_sdk/common_sdk`. Camera tay và đầu thu tay cầm USB của hãng cắm vào Pi.
- **PC.** Ubuntu có card hoặc USB Wi-Fi, Internet để cài đặt. Nên có GPU NVIDIA để train; không có GPU vẫn chạy được test và suy luận (chậm hơn).
- **Đường chạy.** Sàn phẳng, vạch băng keo đen dài khoảng 60 cm, vạch xuất phát, ô 5 × 5 cm ở đầu đường để đặt khối, cốc ở cuối vạch. Giữ ánh sáng và vị trí cốc như nhau trong suốt quá trình.
- **Khối.** Khối 4 cm đỏ hoặc xanh lá, đặt thẳng ở tâm ô. Một lượt thành công khi khối vào cốc trong 120 s và không có người can thiệp.

Chạy từng code block trong đúng terminal (PC hoặc Pi, có ghi rõ). Dừng lại xử lý lỗi trước khi sang bước sau.

> [!IMPORTANT]
> **Kết quả mong đợi.** Dưới mỗi khối lệnh có một ghi chú cho biết terminal phải in gì khi bước đó thành công. So
> sánh trước khi chạy khối tiếp theo. Các con số (frame, thời gian, xung, số test) có thể khác; câu chữ của các dòng
> `[PASS]`, `OK` và `Next:` phải giống. Dừng lại khi thấy `[FAIL]`, `Error` hoặc `Traceback`, hoặc khi lệnh treo quá
> khoảng một phút, rồi tra [mục 14](#14-xử-lý-sự-cố).

> [!WARNING]
> Robot thật sẽ chuyển động. Giữ tay và vật cản ngoài vùng hoạt động, đỡ tay và thân trước khi nhả lực servo, luôn sẵn sàng dừng bằng tay cầm (giữ B 0,5 s).

## 1. Cài PC

Cài công cụ hệ thống và clone repository:

```bash
sudo apt install git openssh-client rsync network-manager iproute2 ffmpeg iw
git clone https://github.com/SangHuynhVan272/spiderpi-pro-imitation-learning.git
cd spiderpi-pro-imitation-learning
```

Cài [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) nếu máy chưa có, rồi tạo môi trường và chạy script cài đặt:

```bash
conda create -y -n spiderpi -c conda-forge --override-channels python=3.12
conda activate spiderpi
bash kit5_arm_act/scripts/00_setup_pc.sh
```

> [!NOTE]
> Kết quả mong đợi: script kết thúc bằng
> `Imports OK. Python: .../envs/spiderpi/bin/python | torch 2.11.0+cu128 | CUDA available: True`
> (`False` trên PC không có GPU NVIDIA), một dòng test `... passed`, rồi
> `LEROBOT_PY=... set in .../kit5_arm_act/config.env. Next: bash kit5_arm_act/scripts/00_doctor.sh; ...`.

PC không có GPU NVIDIA: thay dòng cuối bằng `TORCH_BACKEND=cpu bash kit5_arm_act/scripts/00_setup_pc.sh`.

Script cài PyTorch 2.11, LeRobot 0.6.2 (ghim trong `kit5_arm_act/requirements-pc.txt`) và hai plugin, chạy test và tạo `kit5_arm_act/config.env`. Cần khoảng 6 GB ổ đĩa và 5–15 phút.

Kiểm tra cài đặt (chạy được khi robot đang tắt; dòng đầu in `True` trên PC có GPU):

```bash
python -c "import torch, lerobot; print(torch.__version__, torch.cuda.is_available())"
python -m pytest -q
bash kit5_arm_act/scripts/00_doctor.sh
```

> [!NOTE]
> Kết quả mong đợi: `2.11.0+cu128 True` (PC có GPU), `... passed` và không có `failed`, doctor in
> `[PASS] Python/plugins: 9/9 imports`, `[TODO] Calibration`, `[TODO] HOME`, `[NOT CHECKED] ...` và
> `Next: the PC is ready. TODO is normal before the robot steps: ...`. Hai dòng TODO lúc này là bình thường.
> PC có GPU NVIDIA mà in `False`: xem mục 14 (driver lệch phiên bản, khởi động lại).

Lúc mới clone, `00_doctor.sh` báo thiếu calibration và HOME là bình thường (Bước 3 sẽ tạo).

Mỗi terminal mới: `conda activate spiderpi` trước khi chạy script. Không dùng conda: cài [uv](https://docs.astral.sh/uv/getting-started/installation/), `conda deactivate`, rồi chạy cùng script; venv được tạo ở `~/.local/share/kit5/lerobot` (`source ~/.local/share/kit5/lerobot/bin/activate`).

**Cấu hình.** Script đọc `kit5_arm_act/config.env` (carry đọc thêm `kit5_walk_act/walk.env` và `carry.env`); giá trị mặc định đã khớp robot này.

Làm xong mục này khi PC còn Internet, trước khi vào hotspot robot.

## 2. Kết nối qua Wi-Fi (mặc định)

PC kết nối thẳng vào hotspot của robot: SSID `HW-54001210`, địa chỉ Pi `192.168.149.1`. Không cần router, ROS hay rosbridge.

### 2.1 Vào hotspot robot (PC)

1. Bật robot, chờ khoảng 40 s để Pi khởi động.
2. Trên PC, kết nối Wi-Fi `HW-54001210` (mật khẩu mặc định của hãng: `hiwonder`).
3. Trong terminal trên PC, đăng nhập Pi. User `pi`, mật khẩu mặc định `raspberrypi` (khác mật khẩu Wi-Fi):

```bash
ssh pi@192.168.149.1
```

> [!NOTE]
> Kết quả mong đợi: lời chào của Pi (`Linux raspberrypi ...`) và dấu nhắc của Pi. Nếu 30 s không có gì, PC chưa vào
> `HW-54001210`: Ctrl+C, kiểm tra Wi-Fi rồi chạy lại.

### 2.2 Cố định hotspot (Pi, một lần)

Dịch vụ `wifi.service` của hãng tạo lại hotspot ở mỗi lần khởi động, có lúc đổi kênh hoặc IP, làm Wi-Fi rớt. **Trong phiên SSH trên Pi**, tắt dịch vụ này và giữ một hotspot cố định:

```bash
sudo systemctl disable wifi.service
sudo nmcli con modify HW-54001210 802-11-wireless.mode ap ipv4.method shared ipv4.addresses 192.168.149.1/24 \
  wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp \
  wifi.band bg wifi.channel 11 wifi.powersave 2 connection.autoconnect yes
sudo nmcli con up HW-54001210
```

> [!NOTE]
> Kết quả mong đợi: `Connection successfully activated (D-Bus active path: ...)`; sau đó phiên SSH ngừng phản hồi.

Nếu `nmcli con modify` báo thiếu mật khẩu (psk), thêm `wifi-sec.psk '<mật khẩu>'` vào cuối lệnh đó.

Lệnh cuối khởi động lại hotspot: Wi-Fi rớt khoảng 10 s và phiên SSH ngừng phản hồi. Thoát khỏi Pi, vì Bước 2.3 chạy trên PC:

```bash
exit
```

Nếu terminal không phản hồi, nhấn Enter rồi gõ `~.` để đóng phiên SSH. Kiểm tra PC đã kết nối lại `HW-54001210`.

### 2.3 Cấu hình PC (PC, một lần)

Tắt tiết kiệm pin Wi-Fi cho mạng robot rồi kết nối lại: cài đặt chỉ có tác dụng với kết nối mới.

```bash
nmcli con modify HW-54001210 802-11-wireless.powersave 2 connection.autoconnect-priority 10
nmcli con up HW-54001210
```

> [!NOTE]
> Kết quả mong đợi: `Connection successfully activated (D-Bus active path: ...)`.

Cài SSH key để script đăng nhập không cần mật khẩu (`ssh-copy-id` hỏi `raspberrypi` một lần):

```bash
ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
ssh-copy-id pi@192.168.149.1
ssh -o BatchMode=yes pi@192.168.149.1 true && echo "SSH key OK"
```

> [!NOTE]
> Kết quả mong đợi: dòng cuối là `SSH key OK`. Chạy lần hai thì dòng `WARNING: All keys were skipped because they
> already exist on the remote system` là bình thường.

Nếu PC đã lưu các mạng Wi-Fi khác, tắt tự kết nối của chúng để PC ở lại hotspot robot.

### 2.4 Kiểm tra Pi (mỗi phiên)

Bật robot, chờ khoảng 40 s, đảm bảo PC đang ở `HW-54001210`. Từ thư mục gốc repository:

```bash
bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1
```

> [!NOTE]
> Kết quả mong đợi: `== SSH ==` có `raspberrypi | Raspberry Pi 5 Model B ... | Python 3.11.2`, `== PC Wi-Fi ==` có
> `power saving off`, `== Cameras on the Pi ==` có `/dev/video0`, `== config.env ==` có `Set PI_HOST=...` (lần đầu)
> hoặc `Up to date: PI_HOST=pi@192.168.149.1 CAMERA_INDEX=0`, và dòng cuối là
> `[PASS] Wi-Fi link is fast and steady enough for recording.` Dòng `Pi clock offset: ... s (report only)` là bình
> thường khi dùng hotspot.

Script kiểm tra SSH, camera và tiết kiệm pin Wi-Fi của PC (nếu còn bật, script in lệnh sửa), cập nhật `config.env` và báo độ lệch đồng hồ Pi; không tự đổi đồng hồ hệ thống.

Phần cuối đo đường Wi-Fi khoảng 10 s: tải dữ liệu từ Pi giống luồng camera lúc thu (khoảng 20 Mbit/s) và ping Pi cùng lúc. Các bước trước khi thu gửi rất ít dữ liệu, nên card Wi-Fi yếu vẫn qua hết và chỉ lỗi ở mục 6. Đọc kết luận:

| Dòng cuối | Ý nghĩa | Làm gì |
|---|---|---|
| `[PASS] Wi-Fi link ...` | Đủ nhanh và ổn định | Làm tiếp |
| `[WARN] Wi-Fi link is marginal ...` | Thu được, điều khiển có thể hơi trễ | Thử các bước đánh số nó in ra, rồi chạy lại lệnh kiểm tra |
| `[FAIL] Wi-Fi link too weak ...` | Thu sẽ giật rồi dừng | Làm theo các bước đánh số nó in ra (rút cắm lại card, đổi cổng USB, đặt gần robot) và chạy lại tới khi được `[PASS]` hoặc `[WARN]` |

Phía trên kết luận, script in card Wi-Fi (`USB 2.0 port`, `USB 3 port`, `built-in`, tín hiệu dBm), tốc độ tải, tỉ lệ mất ping, độ trễ lớn nhất, và các dòng `Driver:` nếu driver card báo lỗi trong lúc đo. Phép đo này cũng tự chạy 4 s khi bắt đầu `06_record.sh` và `11_carry_eval.sh robot|demo`, và dừng lệnh nếu `[FAIL]`.

## 3. Chuẩn bị robot: deploy, hiệu chuẩn, HOME

Deploy dùng thư mục riêng trên Pi: `~/kit5_clone` và `~/kit5walk_clone`, mỗi thư mục có `.venv` và `calibration/` riêng. Không ghi đè chương trình gốc, cache hiệu chuẩn hay file dịch vụ khởi động. Phiên điều khiển tạm dừng boot pad đang chạy rồi khôi phục trạng thái trước đó khi kết thúc. Chỉ mở một phiên điều khiển.

Làm một lần, theo đúng thứ tự dưới đây, từ thư mục gốc repository. Lệnh trước chạy xong và đạt thì mới sang lệnh sau.

Đầu tiên chép code lên Pi: script tạo `~/kit5_clone` và môi trường Python trên Pi. Robot không cử động.

```bash
bash kit5_arm_act/scripts/01_deploy_pi.sh
```

> [!NOTE]
> Kết quả mong đợi: `Clone Pi environment OK` và `Original boot service and files were not changed.` (các dòng
> `pygame ... Hello from the pygame community` là bình thường). Nếu treo sau `Deploying clone files only ...` quá
> 30 s, nhấn Ctrl+C rồi chạy lại.

Tiếp theo kiểm tra robot: SDK, dịch vụ của hãng, 5 servo tay (21–25), camera và pin. Robot không cử động. Chỉ đi tiếp khi mọi mục đều đạt.

```bash
bash kit5_arm_act/scripts/02_kit_check.sh
```

> [!NOTE]
> Kết quả mong đợi: báo cáo JSON có 5 `positions`, `battery_mV` (khoảng 12 400 trở lên thì đi an toàn; dưới khoảng
> 12 000 thì sạc), camera `"ok": true`, rồi `Servo reads: 100.0 Hz for all five servos. ...` và
> `Report: .../report.json`. Thỉnh thoảng có `WARNING:root:Reused last position for [...] (1 stale cycles)` là
> bình thường.

Sau khi `02_kit_check.sh` đạt, hiệu chuẩn tay robot. **ĐỠ TAY ROBOT:** sau khi chạy lệnh, servo tay nhả lực; lần lượt đưa từng khớp trong 5 khớp tới hai đầu tầm xoay theo hướng dẫn trên terminal. Mở kẹp hết cỡ và đẩy từng khớp tới tận cùng: HOME cố định bên dưới cần mọi khớp nằm trong tầm đo được (kẹp 111 cần MIN từ 111 trở xuống). Giới hạn khớp đo được lưu ở `kit5_arm_act/calibration/spiderpi_kit5.json`; sau đó script kiểm tra HOME với các giới hạn này, nếu khớp nào chưa tới thì báo tên khớp và yêu cầu hiệu chuẩn lại.

```bash
bash kit5_arm_act/scripts/03_calibrate.sh
```

> [!NOTE]
> Kết quả mong đợi: bảng MIN / POS / MAX chạy trực tiếp khi bạn đưa các khớp, `Saved ranges ...`, nội dung JSON,
> rồi `[PASS] HOME 499,470,60,240,111 lies inside every measured joint range.` và
> `Saved .../calibration/spiderpi_kit5.json. Next: bash kit5_arm_act/scripts/03_home.sh --default ...`.
> Dòng `[FAIL] ... gripper: measured ..., HOME needs 111` nghĩa là: hiệu chuẩn lại và mở kẹp hết cỡ.

Sau đó lưu HOME, tư thế đầu mỗi lượt. Tay tự di chuyển tới HOME cố định `499,470,60,240,111` (base, shoulder, elbow, wrist, gripper): camera nhìn xuống ô đặt khối, kẹp mở. Dọn vùng quanh tay rồi Enter để chạy. Script kiểm tra tay không chùng quá 20 xung và mở camera trên PC; thấy ô đặt khối thì Enter để lưu. HOME cố định giữ góc camera và vị trí gắp giống dữ liệu mẫu, nên không đặt tay bằng tay.

```bash
bash kit5_arm_act/scripts/03_home.sh --default
```

> [!NOTE]
> Kết quả mong đợi: hai lần hỏi Enter, `Feedback {...} | sag {...}` với mọi giá trị sag trong ±20, rồi
> `[SAVED HOME] goal {...}`, `[HOME SYNCED] {...}`,
> `Measured HOME saved on Pi and PC. START and recorder use this HOME. No data recorded.` và
> `Previous boot-pad activity restored after clone setup.` Vài dòng
> `channel 2: open failed: connect failed: Connection refused` ở đầu là bình thường.

Script lưu `kit5_arm_act/calibration/task_home.json` và đặt `HOME_VERIFIED="true"` trong `config.env`. Nếu script báo lệch quá 20 xung hoặc ngoài giới hạn khớp, kiểm tra lại hiệu chuẩn và servo tay.



## 4. HOME carry và boot pad

Từ đây mọi lệnh chạy trong `kit5_walk_act/`. Đầu tiên chép code walk/carry lên Pi (`~/kit5walk_clone`, không đụng `~/kit5_clone`):

```bash
cd kit5_walk_act
bash scripts/01_deploy_pi.sh
```

> [!NOTE]
> Kết quả mong đợi: `Clone Pi environment OK` và
> `Original runtime, calibration cache and boot service were not deployed or restarted.`

Tiếp theo lưu HOME carry. Bài carry có file HOME riêng (`calibration/carry_home.json`) với cùng tư thế `499,470,60,240,111`: tư thế đầu mỗi lượt, và cũng là tư thế tay quay về khi nhấn START sau khi gắp (kẹp vẫn đóng giữ khối) để robot bắt đầu đi. Bật host; tool đưa tay tới tư thế này, đo phản hồi servo trong 1 s, lưu file cùng một ảnh camera trong `evidence/carry/`; rồi tắt host:

```bash
bash scripts/04_start_host.sh --bg
python tools/carry_set_home.py --ip 192.168.149.1 --goal 499,470,60,240,111
bash scripts/04_start_host.sh --stop
```

> [!NOTE]
> Kết quả mong đợi: `Host ready. End this session with B or 04_start_host.sh --stop; ...`, rồi `goal`, `feedback`
> và `error` (mỗi khớp lệch khoảng ±10 trở xuống), `Saved .../calibration/carry_home.json and
> .../evidence/carry/carry_home_<thời gian>.jpg`, và sau lệnh dừng
> `Boot pad resumed after clone session: ['kit5-walk-pad.service']`.

Xem ảnh đã lưu: phải thấy ô đặt khối và kẹp đang mở. `HOME_PULSES` trong `carry.env` đã là `499,470,60,240,111`, không cần sửa.

Sau đó chép HOME carry vào thư mục Pi riêng và mở phiên kiểm tra tay cầm:

```bash
KIT5_TASK=carry bash scripts/01_deploy_pi.sh
KIT5_TASK=carry bash scripts/02_boot_pad.sh --walk
```

> [!NOTE]
> Kết quả mong đợi: `Clone pad test: keep this terminal open. ...`, danh sách 4 bước kiểm tra tay cầm, rồi
> `Pad USB WirelessGamepad: xyz mode, MODE = button 12` và `XYZ mode (2 beeps): ...`.

### Bắt buộc: kiểm tra tay cầm trước khi thu dữ liệu

Làm theo danh sách lệnh in ra; mỗi bước đều có tiếng bíp và một dòng trong terminal:

1. Chế độ XYZ (2 tiếng bíp): cần và R2 / R1 điều khiển tay và kẹp như mục 5.
2. **START**: tay về HOME, giữ nguyên kẹp, rồi sang WALK (1 tiếng bíp) → `Carry: START -> arm HOME keeping gripper ... -> WALK`.
3. Giữ **D-pad lên đủ 9 bước**: robot bám theo vạch → `Forward drift trim: step 2, right 2.50 deg` (bước 2, 5, 8; các lần xoay phải ngắn này là tự động).
4. **R1**: kẹp mở ra → `Carry: R1 -> gripper open ...`.

Ở WALK, nhấn MODE để về XYZ (2 tiếng bíp). Mọi thứ đúng thì nhấn **Ctrl+C** (`KIT5 pad service stopped`, `Boot pad resumed after clone session: [...]`) rồi sang mục 6. Bước nào không có tiếng bíp hoặc không in dòng nào, hay robot lệch vạch, thì xử lý trước khi thu.

**Thông số bước đi.** `carry.env` dùng bước tiến 51 mm, quay 10°, và xoay phải 2,5° sau bước tiến 2, 5 và 8 để bù trôi khi đi thẳng. Nếu robot lệch, chỉnh `KIT5_GAIT_STRIDE_MM` hoặc `KIT5_GAIT_FORWARD_TRIM_DEG` (và `..._EVERY`, `..._FIRST`), dừng rồi mở lại phiên kiểm tra tay cầm ở trên để áp dụng rồi kiểm tra lại. Giữ đúng giá trị đó cho cả lúc thu **và** lúc đánh giá. Thông số bước đi, HOME, camera và FPS được lưu trong dataset và checkpoint (setup contract); lệnh sẽ dừng nếu không khớp.

## 5. Điều khiển tay cầm

Tập trước trong phiên kiểm tra tay cầm (giữ terminal PC mở). Lúc thu dùng đúng các nút này.

| Chế độ | Nút | Tác dụng |
|---|---|---|
| READY | START | Kiểm tra tay ở HOME, bắt đầu ghi ở chế độ ARM |
| ARM | Cần trái / D-pad | Kẹp tiến / lùi và sang ngang (giữ L1 = chậm) |
| ARM | Cần phải lên / xuống | Kẹp lên / xuống (chỉ trục Z: gạt cần phải ngang và Y / A không có tác dụng) |
| ARM | R2 | Đóng kẹp vào khối |
| ARM | START | Tay về HOME vẫn giữ kẹp, chuyển sang LEGS (1 tiếng bíp) |
| LEGS | D-pad lên (giữ) | Đi tiến, 51 mm mỗi bước |
| LEGS | Cần phải sang trái / phải | Quay 10° (giữ L1: bước bằng 1/4) |
| LEGS | R1 | Mở kẹp, khối rơi |
| Bất kỳ | SELECT / X / giữ B 0,5 s | Lưu lượt / thu lại lượt / dừng phiên |

START và R1 là chuyển động tay lập trình sẵn; lúc robot tự chạy, guard dùng đúng các chuyển động này (mục 12).

## 6. Thu dữ liệu

**Trước khi chạy lệnh thu, phải hoàn thành kiểm tra tay cầm và đi 9 bước ở mục 4.**

Đặt tên dataset dạng `spiderpi_carry_<tên>` và dùng đúng tên đó cho mọi phiên:

```bash
KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_team1 bash scripts/06_record.sh 10
```

> [!NOTE]
> Kết quả mong đợi: đầu tiên `[PASS] Wi-Fi link: ... Mbit/s ...` (nếu `[FAIL]` thì phiên không bắt đầu: xem
> mục 2.4), sau đó mỗi lượt có `[SAVED] ... frames=...`, cuối phiên `[DONE] ...`,
> `Saved episodes 0-9 (dataset now has 10).`,
> `Integrity: OK (8 channels, frames/videos, every episode starts at HOME)`, bảng mỗi lượt một dòng (kẹp khoảng
> 650, `arm@HOME ok`) và `Boot pad resumed after clone session: [...]`. Cảnh báo
> `Control loop is running slower (... Hz) than the target FPS` thường gặp, nhiều hơn khi dùng Wi-Fi; dữ liệu vẫn
> tốt khi Integrity là OK. Sạc pin trước các phiên thu dài.

- Mỗi lần chạy thu 10 lượt và ghi nối vào cùng dataset.
- Màn hình READY hiện lượt kế tiếp theo `eval/recording_plan_carry.csv`: khối đỏ và xanh lá xen kẽ, đặt thẳng ở tâm ô.
- Sau mỗi phiên, script kiểm tra các lượt mới (`tools/check_walk_dataset.py`) và ghi một dòng vào `evidence/03_recording/sessions.csv`.

**Quy tắc lái** (để các lượt đồng nhất):

- Giữ D-pad lên liên tục, không ngắt quãng.
- Chỉnh cuối: tối đa một lần quay 10° và một bước thêm; không bước ngang, không dùng L1.
- Bấm R1 ngay khi khối ở trên cốc, rồi SELECT.
- Đặt lại mỗi lượt: robot ở vạch xuất phát, khối ở tâm ô, tay ở HOME, cốc ở cuối vạch.
- Mặc định build dùng mọi lượt đã lưu. Xem lại chất lượng; dùng `KIT5_CARRY_KEEP` để chọn lượt trước khi build nếu cần. Khi đang thu, nhấn X để bỏ lượt hỏng. Không áp dụng chỉ số 39 lượt mẫu cho dữ liệu mới.

Nghỉ giữa phiên: đỡ thân và tay rồi chạy `bash scripts/00_rest.sh rest` (23 servo nhả lực), sẵn sàng thì `bash scripts/00_rest.sh wake`. Mỗi lệnh hỏi bạn đỡ robot rồi nhấn Enter; `rest` kết thúc bằng `Torque is OFF on all 23 servos; the boot pad is paused. ...`, `wake` bằng `All 23 servos have torque again and the walk boot pad runs. ...`. Sau khi nghỉ hoặc bị va, so mỗi chân với chân đối xứng: một servo chân bị trượt sẽ làm đổi dáng đi.

## 7. Xem lại các lượt

```bash
lerobot-dataset-viz --repo-id local/spiderpi_carry_team1 --root data/spiderpi_carry_team1 --episode-index 0
```

> [!NOTE]
> Kết quả mong đợi: cửa sổ Rerun hiện camera, state và action của lượt; terminal in `Logging to Rerun` và thanh
> tiến trình tới 100 %.

Kiểm tra camera tay thấy khối khi tiếp cận, robot đi không dừng lâu, khối được thả trên cốc.

## 8. Tạo dataset train

Đặt tên dataset một lần trong terminal; `build`, `train`, `select` đều đọc biến này:

```bash
export KIT5_CARRY_RAW=spiderpi_carry_team1
bash scripts/10_carry_pipeline.sh build
```

> [!NOTE]
> Kết quả mong đợi: mỗi lượt một dòng (`{'episode': 0, ..., 'kept': ..., 'cut': ...}`), rồi
> `.../spiderpi_carry_team1_intent: N episodes, M frames (validated)`,
> `..._intent_nogaitstate: observation.state ['gait.vx', 'gait.vy', 'gait.wz'] = 0 in M frames` và
> `Next: KIT5_CARRY_RAW=spiderpi_carry_team1 bash scripts/10_carry_pipeline.sh train`.

Kết quả: `data/spiderpi_carry_team1_intent_nogaitstate` (LeRobot v3.0), tạo bằng hai tool:

1. `tools/relabel_carry.py --keep-wait-s 1.0`: lúc đi, frame không bấm nút được gán lệnh kế tiếp của người lái (nhãn ý định); các đoạn chờ (gắp → START, HOME → bước đầu, dừng → R1) cắt còn 1 s; đuôi lượt cắt sau khi kẹp mở 1 s. Lý do: loss L1 của ACT học theo trung vị, nên nhiều frame đứng chờ sẽ dạy model đứng yên.
2. `tools/mask_gait_state.py`: đặt 3 kênh chân của state về 0 (lúc đánh giá cũng đưa 0 vào). Lý do: nếu thấy các kênh này, policy chép lại trạng thái chân của chính nó và đứng im.

**Chia train / val.** Mặc định LeRobot giữ 20 % lượt cuối làm val (`EVAL_SPLIT` trong `config.env`). Muốn chọn lượt val khác: `export KIT5_VAL_HOLD_OUT=1,7,12` (chỉ số episode có trong dataset) trước khi train, và giữ nguyên khi chọn checkpoint.

## 9. Train ACT

```bash
bash scripts/10_carry_pipeline.sh train --steps=40000 --policy.device=cuda
```

> [!NOTE]
> Kết quả mong đợi: `Train/eval split: ... train, ... eval`, thanh tiến trình tới bước cuối, `End of training`,
> `Training snapshot verified`, rồi
> `Checkpoint: .../outputs/train/act_spiderpi_carry_<ngày>_<giờ>/checkpoints/last/pretrained_model ...`.

`KIT5_CARRY_RAW` phải vẫn đang đặt. Hai cờ này là giá trị mặc định của dự án, ghi ra để dễ đổi ngay trên lệnh: `--steps=10000` để chạy thử nhanh, `--policy.device=cpu` khi PC không có GPU NVIDIA (chậm hơn nhiều). Cờ `lerobot-train` khác cũng được chuyển tiếp, ví dụ `--batch_size=4` nếu GPU hết bộ nhớ.

Mỗi lần train có tên run kèm ngày giờ, ví dụ `act_spiderpi_carry_20261129_1430`, nên train nhiều lần trong ngày không bị trùng. Tên run mới nhất được ghi vào `outputs/train/latest_carry_run.txt`; `select` dùng run này nếu không chỉ định. Muốn tự đặt tên: `bash scripts/10_carry_pipeline.sh train act_spiderpi_<tên> --steps=40000`.

**Cấu hình** (ACT trong LeRobot 0.6.2): ResNet18 (ImageNet), dim 512, 4 lớp encoder / 1 lớp decoder, VAE latent 32, trọng số KL 10; chunk 100, `n_action_steps` 20; 40 000 bước, batch 8, lr 1e-5, weight decay 1e-4, seed 1000; checkpoint mỗi 5 000 bước (8 checkpoint).

**Kết quả:**

- `outputs/train/<run>/`: checkpoint, `train.log`, `curves.png`;
- `evidence/04_dataset/split_<run>.csv`: lượt nào là train, lượt nào là val;
- `evidence/05_training/<run>_input.json`: dataset và setup gắn với lần train.

Mở terminal mới thì activate môi trường, `cd kit5_walk_act` và đặt lại `KIT5_CARRY_RAW`.

## 10. Chọn checkpoint offline

```bash
bash scripts/10_carry_pipeline.sh select
```

> [!NOTE]
> Kết quả mong đợi: các dòng `Checkpoint <step>, validation episode <n>: scored`, rồi
> `Selection: .../evidence/07_offline/<run>_select/selection.json (now the default of 11_carry_eval.sh)` và
> `Robot: bash scripts/11_carry_eval.sh verify, then bash scripts/11_carry_eval.sh demo`.

Lệnh chấm run mới nhất (PC không có GPU: thêm `KIT5_SELECT_DEVICE=cpu` phía trước). Mỗi checkpoint được chấm trên các lượt val với 6 kiểu suy luận: `te` (temporal ensembling), `chunk1`, `chunk5`, `chunk10`, `chunk20` (hàng đợi hành động dài tương ứng) và `tegrasp5` (temporal ensembling khi gắp, sau đó hàng đợi 5 bước). Các cổng kiểm tra: tư thế gắp, thời điểm đóng kẹp, hướng đi, không có lệnh nguy hiểm.

Kết quả nằm trong `evidence/07_offline/<run>_select/`, ví dụ `carry_20261129_1430_select/` (`ranking.csv`, `selection.json` kèm sha256 của checkpoint). Lựa chọn mới nhất trở thành mặc định của `11_carry_eval.sh`: nó chọn checkpoint, còn trên robot luôn chạy chế độ `tegrasp5` (mục 11). Xem `ranking.csv` trước khi chạy robot; nếu không checkpoint nào qua cổng, kiểm tra lại dataset, hiệu chuẩn và training.

## 11. Đánh giá trên robot

Dựng đường chạy như lúc thu. Kiểm tra checkpoint và HOME (robot không cử động):

```bash
bash scripts/11_carry_eval.sh verify
```

> [!NOTE]
> Kết quả mong đợi: `Selection: evidence/07_offline/<run>_select/selection.json` và
> `Checkpoint <run> / <step>, offline mode <mode>.`, không có Traceback. Lỗi setup contract nghĩa là calibration,
> HOME hoặc `SETUP_ID` khác với lúc train model (mục 14).

Chạy một phiên demo, ví dụ 10 lượt:

```bash
bash scripts/11_carry_eval.sh demo --10
```

> [!NOTE]
> Kết quả mong đợi: `SpiderPi Pro · Carry task demo`, `TRIAL 01 / 10   DEMO`, `▶ START ...`, `■ STOP ...`, hai câu
> hỏi, `→ D01  TRUE   green   26.5 s   Running total: 1/1`, cuối phiên `SUMMARY`, `Total: ...` và
> `Saved: evidence/06_eval/demo_<ngày>_<giờ>`.

- `demo` không có số là 1 lượt; `demo --5` là 5 lượt. `demo --dry` tập dượt màn hình và câu hỏi với bộ đếm giờ ngắn, không dùng robot.
- Mỗi lượt mở đầu bằng `TRIAL 01 / 10   DEMO`. Đặt robot ở vạch xuất phát và khối đỏ hoặc xanh lá ở tâm ô, rồi Enter (q = dừng phiên): màn hình hiện `▶ START` kèm ngày giờ, bộ đếm giờ, rồi `■ STOP`. Giữ B 0,5 s để dừng robot; lượt đó tính là thất bại.
- Sau mỗi lượt trả lời `t` = thành công (khối trong cốc, không ai chạm robot hay khối) hoặc `f` = thất bại, rồi màu khối đã dùng (`r` = đỏ, `g` = xanh lá); khi thất bại có thể ghi chú một dòng. Tiếp theo là một dòng như `→ D02  FALSE  red    31.0 s   Running total: 1/2`. Policy chỉ nhận camera và state, không được báo màu.
- Hết phiên, terminal in `SUMMARY  YYYY-MM-DD`: mỗi lượt một dòng (màu, true/false, thời gian), tỷ lệ thành công tổng và theo màu, thời gian trung bình của các lượt thành công. Mọi dòng vừa 64 cột, để có thể quay màn hình terminal cạnh video robot.
- Mỗi phiên có thư mục riêng `evidence/06_eval/demo_YYYYMMDD_HHMMSS/`: `trials.csv`, `summary.txt` và một thư mục trace cho mỗi lượt.
- Chạy model khác: `KIT5_CARRY_SELECTION=evidence/07_offline/<run>_select/selection.json bash scripts/11_carry_eval.sh demo --10`.
- `robot RED` / `robot GREEN` chạy layout cố định đỏ / xanh trong `eval/layouts_carry.csv`, khi cần lặp lại đúng một cảnh.

**Cấu hình rollout mặc định** (`11_carry_eval.sh`; đổi giá trị nào thì báo cáo như một cấu hình riêng):

| Thiết lập | Giá trị | Biến |
|---|---|---|
| Kiểu suy luận | `tegrasp5` (hệ số TE 0,01 khi gắp, sau đó hàng đợi 5 bước) | đối số của `robot` |
| Khoá gắp | khi ACT xin đóng, giữ tay tại chỗ và đóng hẳn | `KIT5_CARRY_GRASP_LATCH=1` |
| Thả dự phòng | mở kẹp nếu policy đứng yên 4 s sau khi đi | `KIT5_CARRY_RELEASE_FALLBACK_S=4` |
| Cú quay cuối | lệnh quay đến giữa một bước vẫn được thực hiện, đủ 10° | `KIT5_CARRY_RETAIN_FINAL_TURN=1`, `KIT5_CARRY_FINAL_TURN_FINE=0` |
| Ngưỡng ghi lệnh tay | giữ lệnh tay cho đến khi đổi đủ 2 xung | `KIT5_CARRY_WRITE_DEADBAND=2` |
| Host ghi servo | chỉ ghi servo có đích thay đổi (`--write-changed-joints`) | `KIT5_HOST_WRITE_CHANGED=1` |
| Căn gắp (grasp align) | tắt (chỉ dùng làm thí nghiệm) | `KIT5_CARRY_GRASP_ALIGN=0` |
| Tuổi frame tối đa | 1,5 s | `KIT5_MAX_OBS_AGE_S` |

Lúc thu dữ liệu host luôn ghi đủ 5 servo; `06_record.sh` tự dừng host rollout trước khi thu.

## 12. Kiến trúc policy và thực thi

Policy ACT chạy ở 15 Hz. Input: ảnh RGB 640×480 của camera tay và state 8 chiều (5 khớp tay, 3 kênh gait đặt về 0). Output: 5 lệnh tay (xung servo) và 3 lệnh gait (vx, vy, wz); host chuyển lệnh gait thành bước đi của hãng.

| ACT quyết định (học) | Luật hoặc tầng thấp quyết định |
|---|---|
| Quỹ đạo vươn tay và thời điểm đóng kẹp | Khoá gắp: đóng hẳn khi ACT xin đóng |
| Đi tiến, quay, dừng | Tay về HOME sau khi gắp chắc, mở kẹp khi thả (cùng chuyển động với START / R1) |
| Yêu cầu mở kẹp để thả khối | Khoá chân cho đến khi tay ở HOME và đang giữ khối |
| | Lệnh quay đến giữa một bước vẫn được thực hiện |
| | Thả dự phòng sau 4 s đứng yên |
| | Bước đi của hãng: 51 mm, quay 10°, bù 2,5° sau bước 2, 5, 8 |
| | Host chỉ ghi servo có đích thay đổi (ngưỡng 2 xung) |

## 13. Báo cáo kết quả

- Tỷ lệ thành công = số lượt `true` / tổng số lượt của phiên (bảng cuối phiên demo). Lượt bị dừng bằng B tính là thất bại.
- Ghi kèm: tên dataset, file split, run và checkpoint (sha256 trong `selection.json`), cấu hình rollout, và các failure mode quan sát được.
- Chọn checkpoint trên val; khi đánh giá thì giữ cố định checkpoint, cấu hình guard và cách bố trí, không dùng kết quả đánh giá để chỉnh tiếp.
- Train lại không ra đúng cùng trọng số (cuDNN không tất định): so bằng loss val, cổng offline và tỷ lệ thành công, không bằng sha256.

Kết quả phụ thuộc hiệu chuẩn, dữ liệu mẫu, gait và ánh sáng; hướng dẫn không đảm bảo một tỷ lệ thành công cố định.

## 14. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `Pi ... not reachable` | Robot đã bật và Pi đã khởi động (~40 s), PC đang ở `HW-54001210`; chạy `bash kit5_arm_act/scripts/00_find_pi.sh 192.168.149.1` từ thư mục gốc |
| `Robot is resting; run 00_start_session.sh --wake` | Lần nghỉ trước đã tắt lực mọi servo. Đỡ thân và cánh tay, để trống vùng chân, rồi từ thư mục gốc chạy `bash kit5_arm_act/scripts/00_start_session.sh --wake` (chân về tư thế của hãng) |
| `No action acknowledgement from Pi` | Đường Wi-Fi không tải nổi luồng camera (điều khiển giật trước đó). Chạy `00_find_pi.sh` (Bước 2.4): làm theo lệnh tắt tiết kiệm pin nếu nó in ra, và các bước đánh số dưới dòng `[WARN]`/`[FAIL]`. Sau đó chuyển `data/<dataset>/KIT5_CAPTURE_ERROR.json` ra khỏi thư mục dataset và thu lại (các lượt đã lưu vẫn giữ). Cách cuối cùng là thêm `HOST_EXTRA="${HOST_EXTRA:-} --jpeg-quality 80"` vào `kit5_arm_act/config.env` (băng thông giảm khoảng một nửa, ảnh hơi mờ hơn) |
| `[FAIL] Wi-Fi link too weak for recording` | Do `00_find_pi.sh`, `06_record.sh` hoặc `11_carry_eval.sh` in ra. Làm theo các bước đánh số. Có dòng `Driver:` (ví dụ `failed to get tx report from firmware`) nghĩa là card USB bị treo: rút ra cắm lại. Card USB cắm cổng USB 3 gây nhiễu Wi-Fi 2,4 GHz: dùng cổng USB 2.0 hoặc dây nối USB ngắn. Nếu vẫn lỗi, dùng PC có Wi-Fi gắn trong hoặc card khác. `KIT5_SKIP_LINK_CHECK=1` để vẫn chạy (sẽ trễ) |
| `No action acknowledgement from Pi` kèm `[HINT] ... arm servos stopped answering`, hoặc log host có `Position feedback incomplete` / `No position feedback from servo 21` | Servo bus ngừng trả lời (pin hoặc nguồn servo), không phải lỗi mạng; bus giữ nguyên trạng thái lỗi tới khi tắt/bật nguồn (boot pad khởi động lại liên tục). Đỡ robot, tắt rồi bật lại, sạc pin (khoảng 12,4 V trở lên khi đứng yên; 12,0 V đã lỗi khi đi), từ thư mục gốc chạy `bash kit5_arm_act/scripts/02_kit_check.sh` (đọc được cả 5 servo), rồi thu lại. Nếu pin đầy vẫn lặp lại, kiểm tra dây servo tay |
| `[FAIL] The last session into <dataset> stopped with an error` | `06_record.sh` in ra sau một phiên lỗi. Nếu chưa lưu lượt nào, nó in lệnh `rm -rf` để xóa thư mục rỗng; nếu có, xem lại các lượt đã lưu (mục 7), rồi xóa `KIT5_CAPTURE_ERROR.json` để thu tiếp, hoặc thu với tên mới |
| `[HINT] The Pi could not be reached` / `ssh: ... No route to host` trong phiên | PC mất kết nối. USB Wi-Fi có thể bị treo (`journalctl -k` có `failed to get tx report from firmware`, quét Wi-Fi không thấy mạng nào): rút ra cắm lại hoặc khởi động lại PC, `nmcli con up HW-54001210`, rồi `bash scripts/04_start_host.sh --stop`. Nếu lặp lại nhiều lần, dùng PC có Wi-Fi tích hợp hoặc card khác |
| `CUDA available: False` trên PC có GPU NVIDIA, `nvidia-smi` báo `Driver/library version mismatch`, hoặc trình xem báo `Software rasterizer detected` | Driver NVIDIA đã cập nhật nhưng PC chưa khởi động lại. Khởi động lại, rồi `python -c "import torch; print(torch.cuda.is_available())"` phải in `True`. Thu dữ liệu vẫn chạy khi không có GPU (nhiều cảnh báo `Control loop is running slower` hơn); train thì cần GPU |
| `kit5_arm_act/scripts/...: No such file or directory` | Bạn đang ở `kit5_walk_act/`: dùng `../kit5_arm_act/scripts/...`, hoặc chạy từ thư mục gốc |
| Wi-Fi rớt từng lúc | Kiểm tra Bước 2.2 trên Pi (`systemctl is-enabled wifi.service` phải là `disabled`) và tiết kiệm pin đã tắt trên PC (Bước 2.3) |
| `config.env and measured task_home.json differ` | Từ thư mục gốc chạy lại `bash kit5_arm_act/scripts/03_home.sh --default`; với carry, `HOME_PULSES` trong `carry.env` phải khớp `calibration/carry_home.json` |
| `Existing host has another HOME/stance/configuration` | `bash scripts/04_start_host.sh --stop` rồi chạy lại lệnh |
| `Wrong feature order or shape: action` | Môi trường đang lấy plugin từ checkout khác: chạy lại `00_setup_pc.sh` từ checkout này |
| Setup contract không khớp | Bước đi, HOME, camera hoặc FPS khác dataset/checkpoint: dùng đúng giá trị cũ, hoặc thu dataset mới |
| `Another recording is already running` | Dừng phiên thu kia bằng B (mỗi host chỉ một phiên thu) |
| Robot đi lệch sau khi nghỉ | Kiểm tra horn servo chân so với chân đối xứng; đo lại độ trôi qua 9 bước |

## 15. Cấu trúc repository

| Thư mục | Nội dung |
|---|---|
| `plugins/lerobot_robot_spiderpi` | Plugin robot cho LeRobot: client trên PC, host trên Pi (servo tay, kênh chân, `--write-changed-joints`), setup contract |
| `plugins/lerobot_teleoperator_spiderpi` | Teleop tay cầm có IK cho tay và luồng pad của carry; bộ thu với trạng thái READY/SAVE/huỷ |
| `kit5_arm_act/` | Phần dùng chung: cài PC, `config.env.example`, deploy lên Pi, hiệu chuẩn, HOME, host; chương trình Pi trong `pi/` |
| `kit5_walk_act/` | Bài carry: `carry.env`, script thu / train / chọn / đánh giá, carry guard, tool gán nhãn và che state, boot pad |
| `tests/`, `kit5_walk_act/tests/` | Test không cần phần cứng (không robot, GPU hay mạng) |

## 16. Giấy phép

Code dùng [giấy phép MIT](LICENSE); xem [thông báo bên thứ ba](THIRD_PARTY_NOTICES.md). Đây không phải package chính thức của Hiwonder.

Nguồn gốc chương trình: `tools/reference_manifest.json`, kiểm tra bằng `tools/check_reference.py` (nằm trong `tools/check_release.sh`).
