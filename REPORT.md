# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603230
Link fork GitHub: https://github.com/plastma65/K5-L2-DAY18-TranTuanAnh-2A202603230-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Kaggle, GPU T4 x2 (lab dùng device 0). Rà nhãn trên máy cá nhân bằng Chrome.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | Giữ nguyên | Chỉnh | Thêm | Xóa | Sau khi xuất YOLO |
|---|---:|---:|---:|---:|---|
| test_real (24 ảnh) | 137 | 1 | 3 | 5 | 108 car, 33 person |
| real_train (30 ảnh) | 142 | 3 | 15 | 32 | 144 car, 16 person |

Lỗi nặng nhất của nhãn YOLO26x gán sẵn là coi nắp capo xe ghi hình ở mép dưới ảnh là `car`. Lỗi này lặp lại ở gần như mọi ảnh train, có ảnh tới hai box như r047, r050, r053, r058, và cũng xuất hiện ở ảnh test r019, r030. Phần lớn 32 box bị xóa ở tập train là do lỗi này. Lần đầu tôi còn sót hai box capo ở r019 và r030 của tập test, phát hiện ra khi thấy khung đỏ "bỏ sót" ở mép dưới ảnh `synth_only_misses.jpg`, nên đã xóa, chạy lại `labels` và cả hai baseline. Lỗi thứ hai là bỏ sót người đi bộ nhỏ hoặc bị che: số box `person` ở tập train tăng từ 11 lên 20 sau khi rà. Ở r058 có hai box gần trùng nhau trên cùng một xe trắng ở xa, tôi giữ box bao trọn xe (160,137)–(185,149) và xóa box chỉ phủ nửa xe. Trường hợp khó quyết định là xe bị mép ảnh cắt hoặc bị xe khác che, ví dụ xe trắng đỗ sát mép phải ở r014: tôi vẫn giữ và vẽ box sát phần nhìn thấy theo quy tắc. Xe tải thùng chở hàng ở ảnh đầu tập test cũng được giữ là `car` vì quy tắc tính xe tải, còn xe buýt thì bỏ.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 48.7 | 61.8 | 35.6 | 91.2 |
| synth_only | 31.4 | 38.5 | 24.3 | 95.5 |

Model chỉ học ảnh mô phỏng đạt 95.5 AP50 trên ảnh mô phỏng nhưng chỉ 31.4 trên ảnh thật, nên gap là 64.1 điểm. Recall trên ảnh thật chỉ 24.1% trong khi precision 81%: model ít báo sai nhưng bỏ sót phần lớn vật thể. Trong `synth_only_misses.jpg`, ảnh r028 cho thấy chiếc bán tải trắng đỗ sát camera bên phải, chiếm gần nửa khung hình và bị mép ảnh cắt, hoàn toàn không được phát hiện; dãy xe nhỏ ở xa phía trái cũng bị bỏ sót hết. Khác biệt chính là ảnh CARLA chủ yếu có xe ở cự ly trung bình, hiện đủ thân, mặt sơn phẳng và ánh sáng đều, còn ảnh thật có xe đỗ sát lề bị cắt hoặc che, nhiều xe rất nhỏ ở xa và bề mặt phản chiếu nắng. Ở r014 model có dự đoán chiếc hatchback trắng (khung vàng) nhưng box lệch nên IoU dưới 0.5, vừa bị tính bỏ sót vừa tính dự đoán thừa, tức là lỗi định vị chứ không phải lỗi nhận dạng.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả lượt dùng 400 iterations, imgsz 480, freeze 10, seed 0 (trừ hai lượt kiểm tra seed 1). Mỗi lượt chỉ đổi một yếu tố so với lượt trước.

| Lượt | Thay đổi | AP50 thật | car | person | Quyết định |
|---|---|---:|---:|---:|---|
| thu1 | real_only + 200 synth | 61.1 | 67.0 | 55.3 | Synth có ích, thử ít hơn |
| thu2 | 100 synth | 60.1 | 67.4 | 52.7 | Ngang thu1, chọn 100 làm nền |
| thu3 | thu2 + fliplr 0.5 | 64.0 | 69.0 | 59.1 | Giữ |
| thu4 | thu3 + hsv_s 0.5, hsv_v 0.4, scale 0.5, translate 0.1 | 67.1 | 69.3 | 64.9 | Giữ |
| thu5 | thu2 + mosaic 1.0 | 68.3 | 68.6 | 68.1 | Giữ |
| thu6 | thu2 + offline FDA cho synth (copies 1) | 50.3 | 61.7 | 38.9 | Bỏ |
| thu7 | augmentation của thu4 + mosaic | **70.6** | 65.5 | 75.7 | Chọn |
| thu8 | thu7 + lọc synth `min_car: 1` | 69.0 | 66.2 | 71.7 | Bỏ |
| thu9 | thu8 + real 3 | 66.5 | 68.7 | 64.2 | Bỏ |
| thu10 | thu9 + 800 iterations | 60.5 | 68.3 | 52.8 | Bỏ |

Giả thuyết đầu tiên là thêm ảnh mô phỏng giúp model thấy nhiều vật và điều kiện hơn 30 ảnh thật. thu1 (200 synth) tăng 12.4 điểm so với real_only, chủ yếu ở person (35.6 lên 55.3) vì ảnh synth gần như ảnh nào cũng có người. thu2 với 100 synth chỉ kém thu1 1.0 điểm, mức này nằm trong nhiễu nên tôi chọn 100 làm nền để ảnh thật chiếm tỉ trọng lớn hơn và train nhanh hơn.

Với augmentation đơn giản, thu3 chỉ thêm lật ngang và tăng 3.9 điểm vì cảnh đường gần như đối xứng trái phải. thu4 thêm HSV, scale và translate, tăng thêm 3.1 điểm và đạt recall cao nhất (61.7). Trong `thu4_batch.jpg` ảnh bị thu nhỏ khá mạnh, tạo nhiều vật nhỏ giống xe ở xa trong ảnh thật, box vẫn bám đúng vật sau biến đổi.

Với augmentation nâng cao, thu5 chỉ bật mosaic trên nền thu2 và tăng 8.2 điểm, person tăng mạnh nhất (52.7 lên 68.1). `thu5_batch.jpg` cho thấy mỗi ảnh huấn luyện ghép bốn cảnh, trộn ảnh thật với ảnh CARLA, nên model gặp vật ở nhiều vị trí, cỡ và nền khác nhau. thu6 thử đổi phong cách FDA cho 100 ảnh synth với giả thuyết màu giống ảnh thật sẽ thu hẹp gap, nhưng AP50 giảm 9.8 điểm. `thu6_augmented.jpg` cho thấy FDA tạo vệt màu tím xanh và lóa sáng loang lổ, nhất là ở ảnh đêm và sương, không giống ảnh thật mà còn thêm nhiễu, nên tôi bỏ hướng này.

thu7 ghép các thay đổi có ích (augmentation của thu4 cùng mosaic) và đạt 70.6, cao nhất. Khi soát `*_batch.jpg` tôi thấy nhiều ảnh synth lặp lại cùng cảnh xe buýt CARLA với một người, và `data/synth.csv` có 217/448 ảnh không có ô tô, trong khi tập test thật có 108 car và 33 person. Vì vậy thu8 lọc synth bằng `min_car: 1` để còn 231 ảnh có xe rồi lấy 100. Kết quả car chỉ tăng 0.7 còn person giảm 4.0, tổng giảm 1.6, nên không giữ lọc. thu9 lặp ảnh thật 3 lần (90 lượt thật với 100 synth): precision lên 88.4 nhưng person giảm, model dè dặt hơn. thu10 tăng lên 800 iterations thì giảm còn 60.5, nhiều khả năng do overfit 30 ảnh thật lặp lại. Tôi không sửa `scripts/augment.py`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 48.7 | 61.8 | 35.6 | 53.2 | 71.4 | 91.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.4 | 38.5 | 24.3 | 24.1 | 81.0 | 95.5 |
| thu7 | 30+100+0 | 400 | 480 | 10 | 70.6 | 65.5 | 75.7 | 53.2 | 81.5 | 99.8 |
| thu8 | 30+100+0 | 400 | 480 | 10 | 69.0 | 66.2 | 71.7 | 55.3 | 85.7 | 100.0 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 68.3 | 68.6 | 68.1 | 58.9 | 79.8 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 67.1 | 69.3 | 64.9 | 61.7 | 72.5 | 100.0 |
| thu7_s1 | 30+100+0 | 400 | 480 | 10 | 66.9 | 72.1 | 61.7 | 58.2 | 84.5 | 100.0 |
| thu9 | 90+100+0 | 400 | 480 | 10 | 66.5 | 68.7 | 64.2 | 53.9 | 88.4 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 64.0 | 69.0 | 59.1 | 56.0 | 78.2 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 61.1 | 67.0 | 55.3 | 52.5 | 80.4 | 99.8 |
| thu10 | 90+100+0 | 800 | 480 | 10 | 60.5 | 68.3 | 52.8 | 57.4 | 77.1 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 60.1 | 67.4 | 52.7 | 52.5 | 75.5 | 100.0 |
| real_s1 | 30+0+0 | 400 | 480 | 10 | 51.6 | 60.1 | 43.1 | 52.5 | 71.2 | 80.9 |
| thu6 | 30+100+100 | 400 | 480 | 10 | 50.3 | 61.7 | 38.9 | 49.6 | 72.2 | 99.8 |

Cấu hình đã chọn: **thu7**, gồm 30 ảnh thật cùng 100 ảnh synth không lọc, augmentation fliplr 0.5, hsv_s 0.5, hsv_v 0.4, scale 0.5, translate 0.1 và mosaic 1.0, 400 iterations, imgsz 480, freeze 10.

Với seed 0, thu7 đạt 70.6 AP50 trên 24 ảnh thật, cao hơn real_only 21.9 điểm (48.7). Chạy lại cả hai với seed 1, thu7_s1 đạt 66.9 và real_s1 đạt 51.6, chênh 15.3 điểm. Cả hai seed đều cho mức cải thiện trên 15 điểm, nên kết luận "trộn 100 ảnh synth cùng augmentation hình học, màu và mosaic tốt hơn chỉ dùng ảnh thật" khá vững. Hai yếu tố đóng góp nhiều nhất là thêm ảnh synth (+11.4 ở thu2) và mosaic (+8.2 ở thu5); đổi phong cách FDA là thay đổi có hại nhất (−9.8).

Giới hạn của bằng chứng: tôi dùng cùng 24 ảnh thật để so và chọn trong 12 lượt, nên cấu hình thắng có phần được chọn nhờ khớp ngẫu nhiên với tập nhỏ này và AP50 70.6 nhiều khả năng đánh giá cao hơn thực tế trên tập chấm riêng. Tập test chỉ có 33 person nên AP50 person dao động mạnh: cùng cấu hình thu7 cho person 75.7 với seed 0 nhưng 61.7 với seed 1, tức là chênh lệch dưới khoảng 4–5 điểm giữa các lượt (như thu1 với thu2, hay thu7 với thu8) không đủ để kết luận. Mỗi cấu hình chủ yếu chỉ chạy một seed, nên thứ hạng giữa thu4, thu5, thu7, thu8 có thể đổi nếu chạy thêm seed.
