from flask import Flask, render_template, request, send_from_directory
import os
import librosa
import numpy as np
from qdrant_client import QdrantClient

app = Flask(__name__)

# --- CẤU HÌNH ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DB_PATH = os.path.join(BASE_DIR, 'qdrant_db')
COLLECTION_NAME = "engine_sounds"

# Kết nối DB
client = QdrantClient(path=DB_PATH)


# --- HÀM XỬ LÝ (Giống hệt các bước trước) ---
def compute_features(y, sr):
    try:
        y, _ = librosa.effects.trim(y, top_db=20)
        if len(y) < 0.5 * sr: return None
        features = []
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        features.append(np.mean(mfcc, axis=1))
        features.append(np.std(mfcc, axis=1))
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features.append(np.mean(contrast, axis=1))
        features.append(np.std(contrast, axis=1))
        zcr = librosa.feature.zero_crossing_rate(y)
        features.append([np.mean(zcr)])
        final = np.concatenate(features)
        norm = np.linalg.norm(final)
        return final / norm if norm != 0 else final
    except:
        return None


def search_engine(file_path, top_k=5):
    y_full, sr = librosa.load(file_path, sr=22050, duration=None)
    duration = librosa.get_duration(y=y_full, sr=sr)

    vectors = []
    # Logic cắt lát
    if duration <= 12:
        vec = compute_features(y_full, sr)
        if vec is not None: vectors.append(vec)
    else:
        step = 5;
        window = 10
        for start in range(0, int(duration) - window + 1, step):
            end = start + window
            y_chunk = y_full[start * sr: end * sr]
            vec = compute_features(y_chunk, sr)
            if vec is not None: vectors.append(vec)

    if not vectors: return []

    best_results = []
    for vec in vectors:
        try:
            res = client.query_points(collection_name=COLLECTION_NAME, query=vec.tolist(), limit=top_k).points
            best_results.extend(res)
        except AttributeError:
            res = client.search(collection_name=COLLECTION_NAME, query_vector=vec.tolist(), limit=top_k)
            best_results.extend(res)

    # Lọc trùng
    best_results.sort(key=lambda x: x.score, reverse=True)
    unique = []
    seen = set()
    for hit in best_results:
        fname = hit.payload['filename']
        if fname not in seen:
            unique.append({'filename': fname, 'score': hit.score})
            seen.add(fname)
        if len(unique) >= top_k: break
    return unique


# --- ROUTES (Đường dẫn Web) ---
@app.route('/', methods=['GET', 'POST'])
def index():
    results = []
    if request.method == 'POST':
        if 'file' not in request.files:
            return 'No file uploaded'

        file = request.files['file']
        if file.filename == '':
            return 'No file selected'

        # --- SỬA ĐỔI: Lấy đuôi file gốc (ví dụ .mp3, .m4a) ---
        _, file_extension = os.path.splitext(file.filename)
        temp_filename = f"temp_upload{file_extension}"
        temp_path = os.path.join(BASE_DIR, temp_filename)

        # Lưu file tạm với đúng đuôi của nó
        file.save(temp_path)

        try:
            # Tìm kiếm
            results = search_engine(temp_path)
        except Exception as e:
            print(f"Lỗi xử lý file: {e}")
        finally:
            # Xóa file tạm dù có lỗi hay không
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return render_template('index.html', results=results)

# Route để trình duyệt có thể nghe nhạc từ thư mục data
@app.route('/play/<filename>')
def play_audio(filename):
    return send_from_directory(DATA_DIR, filename)


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)