# AR1 · Robot Descartes bám khe giáp mối bằng thị giác

## Demo và nghiệm thu trên Windows

AR1 chạy độc lập bằng phôi, camera và bộ điều khiển mô phỏng trong MuJoCo. Chạy `python AR1.py official` để xem rãnh cong, hoặc `python AR1.py show-demo --arc` để xem ảnh camera chịu nhiễu hồ quang mô phỏng. Dùng `python AR1.py official-test-strict` để chạy bộ nghiệm thu mô phỏng và xuất số liệu. Ảnh ngoài và các công cụ đo phần cứng là các mục tùy chọn.

Trên giao diện chính, chọn **Đặt hai phôi và chạy** để thử phôi có sẵn, **Chọn ảnh → khoanh một khe hàn** để chọn riêng vùng có một khe trước khi nhận diện, **Hiệu chuẩn ảnh 4 góc + mm** nếu đã đo kích thước phôi phẳng, hoặc **Tự vẽ rãnh** để tạo một khe trên nền trống. Luồng hiệu chuẩn yêu cầu chọn bốn góc phôi và nhập bề rộng/chiều dài đã đo; nó hiệu chuẩn tỷ lệ ảnh, chưa hiệu chuẩn vị trí camera so với robot. Nếu chưa có số đo, ảnh dùng kích thước danh nghĩa của phôi MuJoCo để minh họa.

### Đối chứng kết quả khi bảo vệ

| Câu hỏi | Phép thử | Bằng chứng cần đọc |
|---|---|---|
| AI tìm đúng khe hay chỉ trả một vệt sáng? | Chấm trên ảnh gốc có tâm được rà độc lập. Đánh dấu đoạn không quan sát được. | Xem ảnh gốc, nhãn, dự đoán và số hàng không trả tâm. |
| Vì sao chọn tổ hợp xử lý ánh sáng? | Dùng `photo-val` để xếp phương pháp theo tỷ lệ đúng trong ±5 px trung bình đều qua các điều kiện còn nhìn được. Kiểm tra khung trắng riêng. Dùng `photo-test` để đối chiếu sau khi chọn. | `ranking.csv`, `stress_summary.csv` và `stress_by_image.csv`. Báo tỷ lệ đúng cùng tỷ lệ mất tâm. |
| AI tác động tới robot ở đâu? | Chạy `proof` để so bật/tắt hiệu chỉnh Y trên cùng cảnh. | Ghép nguồn ảnh, điểm đo, thay đổi lệnh Y và vị trí TCP. |
| Mỏ bám bao nhiêu chiều dài khe? | Chạy `official-test`, tính cả vị trí bắt đầu và kết thúc đoạn mỏ đang bám. | Đọc tỷ lệ bao phủ theo X cùng sai số trung bình và lớn nhất. |
| Điểm đầu xuất phát từ camera hay do người nhập? | Trình bày ảnh đầu vào, bốn điểm chỉnh phối cảnh nếu có và điểm đầu đoạn đồng thuận. Sau đó đánh giá riêng điểm đầu vật lý trên phôi có nhãn. | Vòng trắng trên ảnh chỉ đánh dấu đầu đoạn đồng thuận, cần mốc độc lập để xác nhận điểm đầu vật lý. |
| Có đo được sai số theo mm trên phôi thật chưa? | Dùng camera đã hiệu chuẩn và phôi có mốc đo độc lập, sau đó lặp lại qua nhiều phôi và điều kiện. | Kiểm tra sai số quy đổi ảnh sang robot và sai số TCP trên hệ thực. |

Khi thay đổi một thành phần, giữ nguyên dữ liệu, cảnh, tốc độ và các tham số còn lại trong cặp đối chứng. Mỗi số liệu phải đi kèm tập ảnh hoặc đường dẫn log. Với ảnh không có nhãn đã xác minh, ghi rõ trạng thái nhãn.

### Bản chạy chính thức

Với ảnh ngoài, bấm **Chọn ảnh → khoanh một khe hàn**, rồi khoanh một vùng chỉ chứa một khe và cả hai đầu khe. Ảnh xem trước hiển thị ứng viên của hai mô hình bằng xanh và tím, cùng đoạn đồng thuận liên tục bằng cam. Các đầu nối tiếp theo một mô hình vẫn hiện với màu của mô hình đó. Nếu ảnh bị từ chối, cửa sổ vẫn hiển thị dự đoán khi có và báo lý do. Trước khi chạy, kiểm tra đường cam có bám đúng khe dự định; ảnh nhiều khe cần được khoanh riêng. Muốn dùng tỷ lệ mm từ phôi thật, dùng **Hiệu chuẩn ảnh 4 góc + mm** với phôi phẳng có kích thước đã đo; kết quả đó vẫn cần hiệu chuẩn camera–robot trước khi điều khiển phần cứng.

```powershell
& '.\.venv\Scripts\python.exe' '.\AR1.py' official
& '.\.venv\Scripts\python.exe' '.\AR1.py' official-test
```

`official` tự mở và chạy khe cong định trước. Hành trình bám đặt từ X −120 đến +120 mm trên phôi dài 250 mm. Camera quét trước 70 mm. Ở cuối, bộ điều khiển chỉ chạy tiếp nếu dữ liệu đã quét có điểm hợp lệ bao quanh vị trí cần bám. Giao diện báo đoạn bám thực tế theo X. Giới hạn cạnh phôi, nhiễu và các số đo ở đây thuộc mô phỏng.

`official-test` chạy khe thẳng, khe cong, lóa cục bộ, mất ảnh ngắn và lóa kéo dài. Bộ kiểm tra yêu cầu hai ca sạch đi hết, bám ít nhất 95% chiều dài chiếu theo X và sai số lớn nhất ≤ 1 mm. Ca lóa kéo dài phải dừng vì thiếu quan sát. Đây là tiêu chí mô phỏng đặt cho bản demo. Kết quả từng ca nằm trong `AR1_CORE/nghiem_thu_chinh_thuc`.

Chạy từ thư mục AR1 bằng PowerShell.

```powershell
& '.\.venv\Scripts\python.exe' '.\AR1.py' show-demo
& '.\.venv\Scripts\python.exe' '.\AR1.py' test
& '.\.venv\Scripts\python.exe' '.\AR1.py' proof
& '.\.venv\Scripts\python.exe' '.\AR1.py' review-test
```

`show-demo` mở giao diện và chạy AI trên khe cong. `review-test` mở 75 ảnh nguồn TEST của GD4 mix để rà nhãn và lưu nhận xét riêng.

`camera.csv` ghi độ trễ ảnh đến quyết định. `first_y_commands.csv` ghi lần đầu mỗi ảnh được tham chiếu khi bộ điều khiển thay đổi lệnh Y, độ lệch ngang có dấu và tổng thời gian ảnh đến lệnh. Khoảng từ quyết định đến lệnh có thể dài hơn do camera quét trước mỏ 70 mm. Thống kê ảnh đến lệnh chỉ tính trên các ảnh có bản ghi lệnh. Phép thử tắt hiệu chỉnh Y chỉ có tiêu đề trong tệp này.

## Phạm vi

Đây là **mô phỏng MuJoCo**, không điều khiển mỏ hàn thật. Robot có ba khớp tịnh tiến với hành trình X=400, Y=300, Z=250 mm (phân biệt hành trình với kích thước khung). Camera ở trước tâm mỏ 70 mm trên trục tiến X. Hai phôi giáp mối tạo khe chưa hàn. Đơn vị tọa độ trong MuJoCo là mét; log và sai số hiển thị là mm.

## Một giao diện

Giải nén toàn bộ ZIP vào một thư mục có `AR1.py` và `requirements.txt`. Mở PowerShell ngay trong thư mục đó:

```powershell
py -3.12 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r '.\requirements.txt'
& '.\.venv\Scripts\python.exe' '.\AR1.py'
```

Luồng chính mặc định: chọn **Hai phôi · khe thẳng** hoặc **Hai phôi · khe cong**, bấm **Đặt hai phôi và chạy**. MuJoCo dựng hai phôi; camera nhận ảnh mới liên tục, AI/B4 tìm tâm và robot tự bám. Không cần đưa ảnh, nhập kích thước hay vẽ. Chỉ khi chọn **Thử ảnh ngoài** mới cần ảnh và kích thước phôi. Chế độ **Ảnh → tự dựng & chạy** tự trích đường và kiểm tra hai mô hình đồng thuận. Nếu đủ tin cậy, nó dựng hai phôi và bắt đầu vòng camera MuJoCo. Nếu ảnh mơ hồ, robot dừng với lý do cụ thể; không dùng đường vẽ tay để gọi là kết quả tự động. Ảnh nên là mặt phôi phẳng đã chỉnh phối cảnh, gồm **khe trước khi hàn**, không phải vệt hàn đã đắp. Chọn **Ảnh mẫu Kaggle** để thử ngay, kích thước của ảnh mẫu là giả định cho demo. Chọn B4 để đối chứng cùng robot và camera.

Đầu vào ảnh thật là **ảnh tĩnh**: đường do AI/human duyệt được chuyển thành hình khe giữa hai phôi. Sau đó camera MuJoCo tiếp tục nhận ảnh render mới khi robot di chuyển. Không có cách suy ra mm vật lý đáng tin cậy từ ảnh không có thước/hiệu chuẩn. Nhãn mm demo phụ thuộc kích thước nhập và giả thiết ảnh đã khử phối cảnh.

## Đánh giá có thể chạy lại

```powershell
& '.\.venv\Scripts\python.exe' '.\AR1.py' acceptance
```

Chạy bảy lượt; `python AR1.py test` sẽ kiểm tra gói trước rồi chạy cùng bộ nghiệm thu; mở `AR1_CORE\nghiem_thu_he_thong\<thời điểm>\so_sanh.csv`. Mỗi lượt có `AR1_CORE\ket_qua_live\<thời điểm>\camera.csv`, `tcp.csv`, `summary.json`. `mae_mm`, `max_mm` là sai số giữa TCP và khe MuJoCo. `no_center_pct`: phần trăm ảnh không có tâm hợp lệ. `lost_decision_pct`: ảnh bị loại sau quyết định (gồm trễ). `cached_pct`: dùng tọa độ đã quan sát trước để bù look-ahead, **không phải ảnh mới nhận diện**. `fresh_hz` đếm ảnh mới được chấp nhận. `p95_ms` đo từ lấy ảnh tới khi quyết định được xử lý; `rtf` so thời gian mô phỏng và thời gian thực. `quality20` là cổng thử nghiệm thêm cho số liệu mất tâm/loại ảnh <=5%; đây không phải chỉ tiêu được đề bài ấn định.

## Những việc chưa thể gọi là nghiệm thu thực tế

- Checkpoint GD4 hiện huấn luyện với nhãn lịch sử tạm thời; 679 ảnh mô phỏng được dùng huấn luyện, 75 ảnh test lịch sử không phải kiểm định độc lập từ robot thật. Không lấy Dice của mask để thay cho sai số bám mm.
- Ảnh người dùng nhập chưa tự mang thông số camera và kích thước phôi. Muốn kiểm chứng mm ngoài đời cần thước mẫu hoặc hiệu chuẩn homography trên mặt phẳng, điểm kiểm độc lập, và đo quỹ đạo TCP bằng thiết bị khác.
- Hồ quang/tia lửa/bóng là nhiễu mô phỏng; không chứng minh camera thật nhìn thấy khe khi hàn. Camera thật, điện nguồn hàn, cảm biến an toàn và đồng bộ phần cứng không được kết nối.
- Cần chạy `acceptance` trên chính máy Windows để đo FPS/trễ máy đó. Kết quả Linux đi kèm chỉ là kiểm thử tham khảo.

### Kích thước khi thử ảnh ngoài

Giao diện tự lấy **210 × 250 mm** từ giới hạn hai phôi trong `phoi_giap_moi.BOUNDS`. Không có hộp thoại nhập số. Ảnh phải bao trọn phôi nhìn từ trên và đã chỉnh phối cảnh; số mm trên lượt chạy là đơn vị **mô phỏng**, không phải phép đo thật từ ảnh. Tệp `kich_thuoc_gia_dinh.json` ghi rõ giả thiết này cho từng lượt.

Ảnh đầu vào chỉ xác định hình khe trong phôi mô phỏng một lần. Các ảnh sau đó do camera MuJoCo chụp liên tục và điều khiển mỏ ảo. Nếu ảnh ngoài không có khe chưa hàn duy nhất, không được phép tự chọn một vệt hàn hoặc cạnh khác để robot chạy.

### Đối chứng tinh chỉnh tâm rãnh

Chạy `python AR1.py refinement-test` để so sánh AI mặc định với AI tắt bước tinh chỉnh cục bộ tâm rãnh, trong vòng bám kín trên cùng ba seed hình học cho từng điều kiện (ánh sáng sạch và hồ quang mô phỏng đã lọc). Bản tắt tinh chỉnh chỉ dùng làm đối chứng; không tự thay cấu hình mặc định. Kết quả CSV và log được lưu trong `AR1_CORE/doi_chung_tinh_chinh/<thời điểm>`. Đây là đối chứng mô phỏng; chưa xác nhận bằng camera hoặc robot thật.

### Tùy chọn mở rộng nếu triển khai trên robot thật

`python AR1.py photo-test-reviewed` chấm đúng phiên bản nhãn đã duyệt. Mỗi lần chạy xuất `photo_provenance.csv` và `photo_provenance.json` với ảnh gần trùng, ảnh cùng mã gốc và mã phôi có thể truy được so với tập train/validation của checkpoint. Nhóm ảnh tương tự bằng phần mềm chỉ phục vụ sàng lọc trùng lặp.

Công cụ `AR1_CORE/kiem_dinh_thuc.py` đọc dữ liệu thu từ thiết bị và xuất JSON. Các lệnh có thể chạy riêng:

| Lệnh | Dữ liệu cần chuẩn bị |
|---|---|
| `calibration` | CSV cột `role,u,v,x_mm,y_mm,stage_x_mm,stage_y_mm,stage_z_mm`. Dùng ảnh đã khử méo. Ghi từ bốn điểm `fit` trên phôi phẳng ở cùng một tư thế và ít nhất hai điểm `check` khác, trong đó có điểm chụp sau khi bàn trượt dịch XY. Tất cả tọa độ mm dùng chung hệ robot. |
| `tcp` | CSV tham chiếu tâm rãnh đo riêng: `x_mm,y_mm`, sắp X tăng dần. CSV quỹ đạo TCP đo bằng thiết bị độc lập: `time_s,x_mm,y_mm`. Dùng cùng hệ robot, cùng mặt phẳng XY. |
| `vision` | CSV `image,label,condition,run_id,source,reviewed_by` với đường dẫn ảnh và nhãn tương đối so với CSV. Nhãn JSON gồm `visibility` là `visible` hoặc `unobservable` và `centerline_segments` ở pixel gốc. Ghi mã lượt quay hoặc đường hàn tại `run_id`. Các điều kiện là `arc_off`, `arc_on` và `arc_on_filtered`. |
| `replay` | JSON hiệu chuẩn, JSON chấm ảnh, CSV tâm rãnh đo riêng và CSV log `run_id,image,capture_s,command_s,stage_x_mm,stage_y_mm,stage_z_mm,tcp_y_mm,query_x_mm`. Mỗi ảnh có đúng một dòng log. Ghi `query_x_mm` theo trạm X mà bộ điều khiển cần dự đoán. |

```powershell
python AR1_CORE/kiem_dinh_thuc.py calibration diem.csv --plane-z-mm 0 --z-tolerance-mm 0.05 --max-check-mm 0.5 --image-width 640 --image-height 480 --out calib.json
python AR1_CORE/kiem_dinh_thuc.py tcp tam_ranh.csv tcp_do.csv --max-ref-gap-mm 5 --instrument "Camera đo độc lập" --seam-method "Đo tâm bằng bảng mốc" --out tcp.json
python AR1_CORE/kiem_dinh_thuc.py vision khung_hinh.csv --out camera.json
python AR1_CORE/kiem_dinh_thuc.py replay calib.json camera.json tam_ranh.csv log.csv --method AI --max-ref-gap-mm 5 --max-observed-gap-mm 3 --out replay.json
```

Các ngưỡng trong lệnh là ví dụ. Hiệu chuẩn phẳng dùng được với gá camera giữ nguyên góc, ảnh giữ nguyên kích thước, vị trí Z cố định và phôi cùng mặt phẳng đã đo. Khi đổi mặt phẳng hoặc gá, đo lại. Đo TCP báo riêng các mẫu ngoài phạm vi tâm tham chiếu và khoảng thiếu mẫu. Chế độ `vision` chấm AI và B4 theo hàng ảnh 160 × 120, tách ảnh quan sát được với ảnh không thể xác định tâm khi rà nhãn. Kết quả là phép thử ngoại tuyến. Lưu link nguồn gốc và thông tin cấp phép khi dùng ảnh công khai. Dữ liệu thiếu thang đo chỉ công bố sai số theo pixel.

`replay` dùng cùng ảnh đã khử méo và cùng kích thước với lúc hiệu chuẩn. Chương trình chiếu các điểm AI hoặc B4 sang hệ robot, chỉ dùng phần nằm trong vùng các điểm hiệu chuẩn và tìm Y tại đúng `query_x_mm`. Chỉ nối hai quan sát liền nhau trong giới hạn đã đặt. Nếu nhiều đoạn giao trạm X, chương trình báo mơ hồ. Độ lệch dùng cho lệnh là Y quan sát trừ Y của TCP tại thời điểm chụp. Sai số nhận diện là Y quan sát trừ Y tham chiếu đo tại trạm X đó. Chỉ tiêu sai số bám đầu mỏ vẫn lấy từ lệnh `tcp`.

`capture_s` và `command_s` dùng cùng đồng hồ trong một lượt. `command_s` là thời điểm phát lệnh thực sự dựa trên ảnh đó. Để trống khi không có lệnh. Phân vị độ trễ chỉ tính trên ảnh có timestamp lệnh và đi kèm số lượng ảnh đó. Lệnh `replay` phân tích dữ liệu đã ghi, không phát lệnh chuyển động.
