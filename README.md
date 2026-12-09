# Chạy AR1 trên Windows

## Demo và nghiệm thu AR1

Phạm vi chính của AR1 là robot Descartes trong MuJoCo. Demo chạy bằng phôi và camera mô phỏng có sẵn. Không cần camera thật, ảnh tự chụp, robot cơ khí hay dữ liệu TCP ngoài đời để chạy các lệnh bên dưới.

Chạy các lệnh sau tại thư mục chứa `AR1.py`, sau khi cài môi trường Python.

| Tác vụ | Lệnh |
|---|---|
| Mở giao diện, tự chạy một lượt bám rãnh cong với ánh sáng sạch | `./.venv/Scripts/python.exe AR1.py official` |
| Xem robot bám rãnh khi bật hồ quang có lọc mô phỏng | `./.venv/Scripts/python.exe AR1.py show-demo --arc` |
| So AI có và không lọc, B4 và quỹ đạo danh nghĩa trên cùng hình học | `./.venv/Scripts/python.exe AR1.py official-test --arc` |
| Nghiệm thu đường sạch, hồ quang có lọc và các tình huống mất quan sát | `./.venv/Scripts/python.exe AR1.py official-test-strict` |
| So hai bộ nhận dạng trên đúng cùng ảnh GD4 VAL và TEST | `./.venv/Scripts/python.exe AR1.py course-eval` |
| Thử phôi chữ V trong cùng vòng điều khiển | `./.venv/Scripts/python.exe AR1_CORE/live_engine.py --joint chu-v --shape thang --full-course --case ho-quang-loc` |
| Thử dò mép tấm chồng trong cùng vòng điều khiển | `./.venv/Scripts/python.exe AR1_CORE/live_engine.py --joint han-chong --method B4_mep --shape thang --full-course --case ho-quang-loc` |

Các phép thử ghi CSV và JSON trong `AR1_CORE`. Sau mỗi lượt, nút **Bằng chứng lượt chạy** mở đồ thị và ảnh minh họa. `arc_camera.csv` ghi vị trí hồ quang chiếu lên ảnh và tỷ lệ pixel gần bão hòa trong các khung hồ quang. Số đo mm và bộ lọc ánh sáng trong các lệnh trên thuộc môi trường MuJoCo. Xem kết quả và điều kiện đo trong [bản rà soát](DO_AN/RA_SOAT_AR1.md).

Mở PowerShell tại thư mục chứa MO_AR1.py. Lần đầu cần Internet và Python 3.12.

    py -3.12 MO_AR1.py

Chọn Ảnh mẫu Kaggle rồi Đặt hai phôi và chạy. Nút Ảnh → tự dựng & chạy nhận ảnh ngoài. Mẫu 004 chỉ dùng minh họa, kích thước giả định 210 × 250 mm. Video AR1_demo.mp4 ghi lượt ket_qua_live/20261204_160449_119734 ở tốc độ phát 12 FPS. Nhịp đo camera xem trong summary.json. Chạy lại mẫu không mở cửa sổ bằng lệnh sau.

    py -3.12 MO_AR1.py sample

# AR1 · Kiểm chứng vòng điều khiển

Giải nén toàn bộ. Mở PowerShell trong thư mục có AR1.py.

    py -3.12 -m venv .venv
    ./.venv/Scripts/python.exe -m pip install -r requirements.txt
    ./.venv/Scripts/python.exe AR1.py prepare
    ./.venv/Scripts/python.exe AR1.py

Xem DO_AN/DOI_CHIEU.md để đọc tiêu chí và giới hạn. F9 mở ảnh TEST và nhãn tạm. F8 mở bảng đối chứng gần nhất, có thể là kết quả đóng gói trên Linux.
Đo lại bằng các lệnh dưới đây.

    ./.venv/Scripts/python.exe AR1.py course-eval
    ./.venv/Scripts/python.exe AR1.py photo-test
    ./.venv/Scripts/python.exe AR1.py paired
    ./.venv/Scripts/python.exe AR1.py proof

Dùng course-eval cho bảng chính trên cùng ảnh. Xem DO_AN/NGHIEM_THU_VA_BAO_CAO.md.
Giữ checkpoint và tinh chỉnh mặc định vì VAL có MAE nhỏ hơn. TEST cũ đã được xem nhiều lần.
Kiểm tra nhóm và hash pixel khai báo của manifest huấn luyện với VAL/TEST mm, chưa xác minh độc lập từng phôi thật.

Paired so vòng kín trên hai seed × ba điều kiện × hai phương pháp. Xem AR1_CORE/paired/<lượt>/index.html.
Cột x_mm_at_capture_s trong tcp.csv ghi tọa độ X làm tròn 0,1 mm cùng thời điểm chụp của các điểm dùng để nội suy hoặc lấy trung vị.
audit_pairs.py dựng lại mục tiêu Y từ vision_points.csv và kiểm tra camera.csv. Tuổi ảnh mới nhất khác thời gian chờ mỏ đến vị trí đã quét.
Mất tâm đếm ảnh xử lý không có tâm. Sai số TCP đo riêng. Các bảng cũ dưới đây thuộc các lượt trước, không gộp thành kết quả mới.

# AR1 · Robot Descartes bám rãnh bằng thị giác

## Nhìn thấy từng bước AI điều khiển robot

Một lượt chạy giờ hiện thêm đồ thị X–Y: đường cam là TCP mỏ, đường vàng là tâm rãnh chuẩn MuJoCo **chỉ dùng để chấm điểm**. Sau lượt, bấm `Bằng chứng lượt chạy` để mở `bang_chung.html`: bốn ảnh giai đoạn, đồ thị, số liệu và liên kết tới `detection_frames.csv`, `vision_points.csv`, `tcp.csv`. Quyết định `Mất tâm`, `Ảnh trễ` và `Nhảy tâm` không được nạp thành điểm điều khiển; nếu không có quan sát tin cậy hệ thống dừng. Vẽ báo cáo sau khi kết thúc để tránh tăng trễ vòng lặp. Đối chứng `python AR1.py proof` vẫn so sánh đúng cùng một khe khi bật/tắt hiệu chỉnh Y.

**Ảnh tĩnh ngoài**: mô hình đọc ảnh một lần để đề xuất đường phôi, rồi dựng hai phôi MuJoCo. Trong lượt chạy, camera MuJoCo chụp những ảnh mới liên tiếp, AI xử lý và điều khiển mỏ. Đây là thử vòng kín trên *phôi mô phỏng dựng từ ảnh*, không phải webcam nhìn một phôi thật đang thay đổi. Muốn chứng minh vòng kín trên phôi thật phải dùng luồng camera/video có timestamp cùng hiệu chuẩn camera–mỏ và nhãn kiểm thử độc lập; tính năng này chưa có trong giao diện mô phỏng này. Khi chưa đủ tin cậy về đường rãnh ảnh tĩnh, robot không nên chạy.

## Nâng cấp kiểm tra phôi mới và khoảng cách đến thực tế

### Vì sao camera và mỏ nhìn như đi khác nhau?

Camera gắn cứng **trước TCP 70 mm theo X**, không lệch theo Y. Trong 3D, chấm xanh ngọc là vị trí camera chiếu xuống mặt phôi, chấm cam là TCP chiếu xuống phôi. Khoảng cách của hai chấm theo hướng tiến là chủ ý. Giai đoạn `Quét trước · mỏ nâng`: camera nhìn khe trước, mỏ chưa được tính là đang bám. Từ đoạn đã đo, mỏ hạ và lệnh Y đưa TCP tới khe; kiểm tra `tcp.csv` và biểu đồ `proof` để xác nhận. Không dùng hình chiếu phối cảnh đơn lẻ để kết luận mỏ đang bám đúng hay sai. `summary.json` xuất khoảng cách gá đo từ pose MuJoCo và cao độ TCP khi quét/bám.

Chọn `Hai phôi · rãnh mới ngẫu nhiên` trong giao diện để sinh một rãnh mới sau khi checkpoint đã cố định. Seed được lưu trong `summary.json`; hình học chuẩn chỉ dùng chấm sau khi suy luận. Trong khi chạy, dấu vàng là tâm chuẩn để trình bày, đỏ là tâm AI và xanh là mask. Để chạy kiểm tra có thể lặp lại trên ba phôi và ba điều kiện, nhập:

    .\.venv\Scripts\python.exe AR1.py realism-test
    .\.venv\Scripts\python.exe AR1.py calibration-sensitivity

Đọc `AR1_CORE/thu_phoi_moi/<thời điểm>/ket_qua.json` và `AR1_CORE/do_nhay_hieu_chuan/<thời điểm>/ket_qua.json`. **Không bỏ ca thất bại.** Trên CPU Linux kiểm thử: seed 17 sạch END, MAE 0,036 mm, 20,64 Hz; seed 23 lóa OFFSET, đã dừng do ngưỡng lệch 25 mm; seed 31 khói END, MAE 0,054 mm, 21,43 Hz. Đây là kết quả ba phôi được chọn trước, chưa phải tỷ lệ tổng quát của tất cả phôi. Kết quả phụ thuộc máy và phần mềm; chạy lại trên Windows để đo của bạn. Ở cấu hình GD4 minh họa, +1 pixel ngang thay đổi khoảng 0,492 mm, sai +1 mm pose camera Y đổi kết quả 1 mm, sai 2 mm mặt phẳng Z đổi khoảng 0,479 mm tại điểm mẫu. Đây là độ nhạy giả định, không phải dung sai camera thật.

### Yếu tố thực tế và trạng thái trong bản này

| Yếu tố cần khảo sát | Hiện trạng và bằng chứng | Chưa được suy ra |
|---|---|---|
| Hai phôi giáp mối chưa hàn, khe thẳng/cong, độ lệch ban đầu | Mesh hai phôi có khe hở, sinh rãnh mới bằng seed, log hình học chuẩn tách khỏi điều khiển | Biến dạng nhiệt, khe thay đổi theo chiều sâu và kẹp phôi thật |
| Bề mặt, xước, phản xạ, khói, tia, lóa ngắn, mất ảnh | Có ca nhiễu tổng hợp và báo mất bám/dừng; TEST GD4 phân theo điều kiện | Quang phổ hồ quang, phơi sáng tự động, lọc quang, ảnh từ đúng camera thật |
| Camera, độ sâu, nhìn trước mỏ, pixel → mm | Pose và tiêu cự MuJoCo; camera trước mỏ 70 mm; kiểm tra độ nhạy từng sai số | Hiệu chuẩn nội tại/méo ống kính, ngoại tại camera–mỏ, đồng bộ thời gian được đo thật |
| Chuyển động X/Y/Z, bù nhìn trước, trễ ảnh và lệnh | Giới hạn hành trình XML; log thời điểm ảnh, mục tiêu Y, lệnh Y, quỹ đạo và RTF | Sai số cơ khí, rung, backlash, trễ truyền động và độ chính xác TCP thật |
| Rãnh không nhìn thấy, nhiều rãnh, lệch lớn | Có điều kiện từ chối và dừng thay vì tùy tiện tiếp tục | Tỷ lệ dừng trên phôi thật và cách khôi phục tự động an toàn |
| Sai số thực tế | Chưa có chuẩn đo độc lập trên phôi thật | Không được gọi sai số MuJoCo là sai số thực tế |

Vòng điều khiển này theo dõi **rãnh chưa hàn trong ảnh của camera mô phỏng**, không tính nhiệt, bể hàn hay chất lượng mối hàn. Mặt phôi là một mặt phẳng z=170 mm; nếu bề mặt cong, thay đổi cao độ hoặc góc nhìn, phép quy đổi hiện tại có thể sai. Không thể chứng nhận vận hành trên robot vật lý chỉ bằng dữ liệu tổng hợp. Trước thử nghiệm máy thật, cần người có chuyên môn đo hiệu chuẩn trên thiết bị thật, chuẩn bị bộ ảnh phôi chưa hàn độc lập có nhãn tâm, đánh giá lại độ phủ/lỗi tối đa theo mm, và đo độ trễ toàn hệ thống. Không tự kích hoạt nguồn hàn từ kết quả mô phỏng.

Bản nghiên cứu trên MuJoCo. Giải nén toàn bộ rồi mở PowerShell tại thư mục chứa AR1.py. Dùng Python 3.12.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe AR1.py

## Chạy robot

Chọn Rãnh lượn sóng, U-Net GD4 mix và Chạy robot. Kéo chuột để xoay, lăn để phóng hoặc chọn Toàn máy. Vệt cam là vị trí mỏ chiếu lên phôi. Mô phỏng chuyển động, chưa mô phỏng nhiệt và kim loại nóng chảy.

Ba trục 400 × 300 × 250 mm. Mỏ tiến theo +X, camera ở trước 70 mm. Mỏ được nâng khi camera quét trước, rồi hạ tại đoạn bắt đầu bám. Đo sai số bám Y trên đoạn X từ -55 tới khoảng +49 mm. Kết thúc trước mép phôi để điểm camera chiếu xuống vẫn ở trên mặt phôi. Tia camera cắt mặt Z = 170 mm. Độ lệch ngang là 1000 × (Y tâm − Y mỏ) khi tọa độ tính bằng mét. Dữ liệu điều khiển là tọa độ đo theo X lưu trong bộ nhớ. Gần cuối dùng đoạn đã quét nếu phôi cố định. Tọa độ hình học chuẩn chỉ dùng chấm sai số. Mất quan sát kéo dài sẽ dừng.

## Ảnh thật

Chọn Ảnh mẫu Kaggle, bật Ảnh → tự chạy nếu đồng thuận, nhấn Chạy robot. Kích thước 210 × 250 mm và khe 2 mm là giả định để minh họa. Ảnh riêng phải là vùng phôi phẳng, đã chỉnh méo và phối cảnh, biết kích thước thật, một rãnh tối chạy dọc. V5 đề xuất đường. GD4 mix kiểm tra trên đoạn bám. Cần ít nhất 20 hàng và ít nhất 90% hàng đồng thuận trong 4 mm. Đây là ngưỡng thử nghiệm, không bảo đảm sai số thực. Khi tắt tự chạy, bạn duyệt đường bằng mắt. Với ảnh chưa hiệu chuẩn, dùng nút Ảnh tự động để xem mask và đường đề xuất ở đơn vị pixel.

## Dữ liệu và huấn luyện

GD4 có 60 nhóm × 20 khung, seed 42. Kiểm tra hash, chia nhóm và sàng lọc trùng/gần trùng. 685 ứng viên TRAIN, 147 VAL, 154 TEST, 214 loại. Bộ trộn loại thêm 6 ứng viên TRAIN. Nhãn GD4 là dải quanh tâm, bề rộng dải không biểu diễn kích thước khe. Chỉ dùng các nhãn mm đủ điều kiện hình học. Trong bộ 600 ảnh lịch sử có 349 TRAIN, 76 VAL, 75 TEST và 100 GAP loại. Nhóm tương đồng chưa chứng minh các phôi vật lý độc lập. Nhãn lịch sử còn tạm thời.

U-Net nhỏ học từ đầu với 1.028 ảnh TRAIN, ảnh xám 160 × 120, AdamW, BCE có trọng số + Dice, thay đổi sáng, lật và thêm nhiễu. Chọn epoch và ngưỡng theo Dice trên VAL thật. Checkpoint nghiên cứu trong AR1_CORE/thu_nghiem_anh_that/gd4_mix. Chỉ thí nghiệm trong MuJoCo. Lệnh train tạo thư mục mới và không thay checkpoint của giao diện.

    .\.venv\Scripts\python.exe AR1_CORE/sinh_du_lieu_gd4.py --mode verify --out data_gd4_1200
    .\.venv\Scripts\python.exe AR1.py train-mixed-research --epochs 12
    .\.venv\Scripts\python.exe AR1_CORE/test_gd4_mix.py
    .\.venv\Scripts\python.exe AR1_CORE/stress_images.py

test_mm.json so sánh trên 66 ảnh TEST GD4 có nhãn mm. Dùng hai hàng giữa, suy luận AI hai chiều lật ngang. MAE và max chỉ tính trên ảnh có kết quả. stress.json dùng 24 hình học × 4 điều kiện mới, thống kê % hàng đúng trong 5 pixel gốc hoặc % báo nhầm với nền trống. Đây là kiểm tra tổng hợp. stress.png có tâm chuẩn xanh, tâm dự đoán đỏ. Vòng kín dùng một lượt AI, kiểm tra tương phản hai phía và tinh chỉnh tâm theo độ tối cục bộ.

## Đo thời gian thực

### Chứng minh ảnh có tác động đến chuyển động

    .\.venv\Scripts\python.exe AR1.py proof

Chạy cùng một khe cong trong MuJoCo hai lượt: `closed` dùng ảnh camera và AI để ra lệnh Y; `open` vẫn đọc ảnh và chạy trục X, nhưng tắt hiệu chỉnh Y. Mở `AR1_CORE/bang_chung_vong_bam/<thời điểm>/doi_chung.png` để so sánh đường mỏ với khe thật. `ket_luan.json` chứa MAE, lỗi cực đại, ảnh mới hợp lệ/giây, P95 ảnh đến lệnh, hệ số thời gian mô phỏng và số lệnh Y khác 0. Mỗi thư mục `closed`/`open` chứa `tcp.csv`, `camera.csv`, `vision_points.csv`. Hình học khe chuẩn chỉ dùng để chấm điểm, không cấp cho bộ điều khiển. Để xem trực tiếp trên một giao diện, chọn `AI · tắt hiệu chỉnh Y` rồi chạy lại cùng cảnh, quan sát Y camera, Y mỏ, lệnh Y và tuổi ảnh ở dòng trạng thái.

Kiểm tra `causal_check_pass` và `soft_realtime_gate` trong JSON; chạy trên máy Windows của bạn trước khi báo cáo đạt. Phép A/B này chứng minh tác động của vòng điều khiển thị giác trên **cảnh MuJoCo đó**. Nó chưa chứng minh độ chính xác AI với mọi ảnh thật: cần một tập ảnh thật độc lập có tâm rãnh do người kiểm tra, hiệu chuẩn camera theo mặt phôi và đo lại sai số mm. Số FPS suy luận riêng không thay thế phép đo cả vòng điều khiển. Đây là thời gian thực mềm của mô phỏng, không phải thời gian thực cứng của robot vật lý.

### Chứng minh nhận diện trên ảnh chưa dùng để huấn luyện

    .\.venv\Scripts\python.exe AR1.py evidence-test

Script dùng **chính detector của vòng điều khiển** trên 66 ảnh GD4 TEST có nhãn mm hình học. Mở `AR1_CORE/bang_chung_nhan_dien/<thời điểm>/anh_doi_chieu.png`: dấu vàng là tâm hình học, vòng đỏ là tâm detector, màu xanh là vùng mask. `tung_anh.csv` ghi cả ảnh mất tâm, `ket_qua.json` ghi độ phủ, MAE và lỗi lớn nhất trên ảnh có kết quả, tỷ lệ đúng trong 1 mm **trên toàn bộ 66 ảnh**, kèm phân nhóm theo nhiễu. Số thử trên Linux: 61/66 tìm được tâm, mất tâm 7,58%, MAE 0,298 mm trên 61 ảnh, lỗi lớn nhất 1,677 mm; 83,33% toàn bộ 66 ảnh đúng trong 1 mm. Ngưỡng mất tâm 5% **chưa đạt trên TEST này**. Ảnh GD4 vẫn là ảnh MuJoCo từ cùng họ bộ sinh; đây chưa phải kiểm chứng trên phôi thật độc lập.

Trong giao diện, dấu vàng là hình học mô phỏng chỉ để chấm, đỏ là tâm AI dự đoán, xanh là mask. `detection_frames.csv` ghi tâm chuẩn và tâm dự đoán của ảnh đang quan sát; `vision_points.csv` ghi điểm được chấp nhận để điều khiển; `tcp.csv` ghi mục tiêu, lệnh và sai số quỹ đạo. Một ảnh bị từ chối vì trễ hoặc mất tâm không được xem là bằng chứng AI điều khiển thành công. Giá trị mm giả định mặt phôi phẳng z=170 mm và pose camera lý tưởng từ MuJoCo. Khi dùng camera thật, phải chụp bảng chuẩn tại đúng mặt phôi, đo nội tại/méo, ngoại tại camera–mỏ, sai số thước đo và kiểm lại sai số mm; **không suy ra sai số thực chỉ từ ảnh hoặc từ kết quả MuJoCo**.

    .\.venv\Scripts\python.exe AR1_CORE/benchmark20.py
    .\.venv\Scripts\python.exe AR1_CORE/plot20.py

Camera đặt mục tiêu 30 Hz. Vật lý bước 1 ms. Độ trễ tính từ trước dựng ảnh đến quyết định nhận/giữ lệnh, không tính thời gian chờ mỏ tới điểm đã đo. Log trong AR1_CORE/ket_qua_live. Báo cáo nhiều lượt trong AR1_CORE/bench20. Benchmark dựng hai luồng hình, không mở cửa sổ Tk. Giao diện còn kiểm tra tốc độ cập nhật ảnh Tk và lưu display.json.

Tiêu chí thử nghiệm soft20 yêu cầu hoàn tất hành trình, trung bình ít nhất 20 phép đo mới được nhận mỗi giây, P95 dưới 50 ms và RTF trong [0,95, 1,05]. Tính cả quét trước, loại thời gian nạp và tạm dừng. Đọc cả late, missed, unfinished và max_ms để thấy nhịp trễ. decision_hz gồm cả lệnh dùng đoạn đã quét, fresh_hz chỉ tính đo mới. no_center_pct tính trên ảnh xử lý. MAE và max trong tcp.csv tính trên mẫu vị trí mỏ của đoạn bám. TIMEOUT là kết quả mong đợi khi lóa kéo dài. Các số liệu này không chứng nhận thời gian thực cứng.

## Kết quả bản đóng gói

CPU Linux, MuJoCo 3.3.7, dựng hai luồng hình. Chưa đo cửa sổ Tk Windows. Mỗi lượt có mã thư mục trong runs.json.

| Cảnh | Kết thúc | Đo mới Hz | P95 ms | Trễ | Bỏ nhịp | MAE mm | Max mm |
|---|---|---:|---:|---:|---:|---:|---:|
| song AI sach | END | 23.57 | 41.05 | 7 | 20 | 0.050 | 0.177 |
| song AI sach | END | 24.84 | 30.23 | 3 | 5 | 0.047 | 0.163 |
| song AI sach | END | 25.46 | 19.08 | 0 | 0 | 0.045 | 0.155 |
| thang AI sach | END | 25.10 | 23.61 | 1 | 6 | 0.016 | 0.018 |
| thang B4 sach | END | 21.77 | 20.61 | 2 | 1 | 0.086 | 0.323 |
| song AI loa-keo-dai | TIMEOUT | 24.43 | 22.52 | 2 | 5 | 0.057 | 0.156 |
| photo AI sach | END | 25.14 | 24.62 | 2 | 3 | 0.060 | 0.247 |

Chỉ số lượt TIMEOUT tính trên đoạn đã đi. Dice TEST thật 0,695 so với 0,638 của extended_cpu. Hai bản có khác biệt cả dữ liệu và cách huấn luyện. Theo phép chấm cũ khác cách chọn điểm của vòng bám, GD4 mix có kiểm tra tương phản trả 61 tâm với MAE 0,197 mm. B4 trả 46 tâm với MAE 0,629 mm. Các tập có kết quả khác nhau.

Ảnh cong curve_preview.png là ví dụ phát triển phương pháp cân bằng tương phản. Đường cam chưa có chuẩn đối chiếu hoặc hiệu chuẩn mm. Bộ stress tổng hợp có 81,81% hàng đúng trong 5 px khi lóa. Chưa có nghiệm thu trên phôi thật độc lập.
