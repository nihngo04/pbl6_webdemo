Oriented RCNN Web Demo (CPU, Windows)

Mục tiêu: Sau khi clone project từ GitHub về máy Windows (dù máy đang có Python khác 3.10), tạo môi trường Python 3.10 + cài thư viện + chạy web.

--------------------------------------------------------------------
1) YÊU CẦU
--------------------------------------------------------------------
- Windows 10/11
- Đã cài Python 3.10.x (khuyến nghị 3.10.7)
  Kiểm tra:
    C:\> py -3.10 --version
  Nếu không có py launcher thì dùng đường dẫn python310.exe.

- Git (để clone project)

--------------------------------------------------------------------
2) CẤU TRÚC FILE BẮT BUỘC
--------------------------------------------------------------------
Trong thư mục project sau khi clone phải có:

ocnn_web\
  app.py
  infer_utils.py
  requirements.txt
  templates\
    index.html
    result.html
  static\
    uploads\
    outputs\
    style.css
  models\
    orcnn\
      oriented_rcnn_r50_fpn_1x_dota1024_kaggle.py
      oriented_rcnn_dota1024.pth

LƯU Ý:
- 2 file model (config + checkpoint) phải tự copy vào đúng: models\orcnn\
- Checkpoint .pth có thể ~300MB, không cần commit lên Git nếu dùng tải riêng.

--------------------------------------------------------------------
3) TẠO VENV BẰNG PYTHON 3.10 (BẮT BUỘC)
--------------------------------------------------------------------
Mở PowerShell tại thư mục project:

(Option A) Dùng py launcher:
  cd E:\path\to\ocnn_web
  py -3.10 -m venv .venv

(Option B) Nếu có đường dẫn python310.exe:
  cd E:\path\to\ocnn_web
  "C:\Users\<YOU>\AppData\Local\Programs\Python\Python310\python.exe" -m venv .venv

Kích hoạt venv:
  .\.venv\Scripts\activate

Kiểm tra đúng Python:
  python --version
  (phải là 3.10.x)

Nâng pip (đúng cách trong venv):
  python -m pip install --upgrade pip

--------------------------------------------------------------------
4) CÀI THƯ VIỆN (CPU)
--------------------------------------------------------------------
Cài theo requirements.txt:
  pip install -r requirements.txt

Kiểm tra nhanh:
  python -c "import torch; import mmcv; import mmdet; import mmrotate; print('OK')"
  python -c "import mmcv._ext; print('mmcv _ext OK')"

Nếu dòng mmcv._ext OK không hiện -> bạn cài sai mmcv (thiếu ops). Cài lại đúng mmcv-full.

--------------------------------------------------------------------
5) CHẠY WEB
--------------------------------------------------------------------
Trong venv (.venv) đang active:

  python app.py

Mở trình duyệt:
  http://127.0.0.1:5000

--------------------------------------------------------------------
6) LỖI THƯỜNG GẶP
--------------------------------------------------------------------
(1) No file part khi upload:
- Tên input trong HTML phải khớp với Flask.
  Ví dụ nếu app.py dùng: request.files["file"]
  thì input phải là: <input type="file" name="file">

(2) Lỗi mmcv._ext not found:
- Do cài mmcv-lite / mmcv sai.
- Kiểm tra: python -c "import mmcv._ext"

(3) Muốn chạy lại sạch:
- Deactivate venv: deactivate
- Xoá folder .venv
- Tạo lại từ bước 3.

--------------------------------------------------------------------
7) MÁY KHÁC CLONE VỀ CÓ CẦN CÀI LẠI GÌ KHÔNG?
--------------------------------------------------------------------
Có.
- Máy khác bắt buộc phải:
  (a) có Python 3.10.x
  (b) tạo venv
  (c) pip install -r requirements.txt
Project không tự mang theo thư viện khi clone.
