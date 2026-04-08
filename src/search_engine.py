import os
import librosa
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models

# --- CẤU HÌNH ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, 'qdrant_db')
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Kết nối Qdrant
client = QdrantClient(path=DB_PATH)
COLLECTION_NAME = "engine_sounds"
VECTOR_SIZE = 95  # Khớp với extractor.py


def compute_features(y, sr):
    """Tính toán vector đặc trưng (Logic giống hệt extractor.py)"""
    try:
        y, _ = librosa.effects.trim(y, top_db=20)
        if len(y) < 0.5 * sr: return None

        features = []
        # 1. MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        features.append(np.mean(mfcc, axis=1))
        features.append(np.std(mfcc, axis=1))

        # 2. Spectral Contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features.append(np.mean(contrast, axis=1))
        features.append(np.std(contrast, axis=1))

        # 3. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)
        features.append([np.mean(zcr)])

        final_vector = np.concatenate(features)
        norm = np.linalg.norm(final_vector)
        if norm == 0: return final_vector
        return final_vector / norm
    except Exception:
        return None


def process_query_audio(file_path):
    """Xử lý file đầu vào (Cắt lát nếu file dài)"""
    try:
        y_full, sr = librosa.load(file_path, sr=22050, duration=None)
        duration = librosa.get_duration(y=y_full, sr=sr)

        vectors = []
        if duration <= 12:
            print(f"   ℹ️ Xử lý nguyên bản (Độ dài: {duration:.1f}s)")
            vec = compute_features(y_full, sr)
            if vec is not None: vectors.append(vec)
        else:
            print(f"   ℹ️ Phát hiện file dài ({duration:.1f}s) -> Cắt lát...")
            step = 5;
            window = 10
            for start in range(0, int(duration) - window + 1, step):
                end = start + window
                y_chunk = y_full[start * sr: end * sr]
                vec = compute_features(y_chunk, sr)
                if vec is not None: vectors.append(vec)

            # Xử lý đoạn đuôi
            if duration % step != 0:
                y_last = y_full[-window * sr:]
                vec = compute_features(y_last, sr)
                if vec is not None: vectors.append(vec)

        return vectors
    except Exception as e:
        print(f"❌ Lỗi đọc file: {e}")
        return []


def search(query_input, top_k=5):
    # Kiểm tra file đầu vào
    if not os.path.exists(query_input):
        query_input = os.path.join(DATA_DIR, query_input)
    if not os.path.exists(query_input):
        print(f"❌ Không tìm thấy file: {query_input}")
        return

    print(f"\n🎧 Đang phân tích file: {os.path.basename(query_input)}...")
    query_vectors = process_query_audio(query_input)

    if not query_vectors:
        print("❌ Không trích xuất được đặc trưng âm thanh nào.")
        return

    best_results = []
    print(f"   🔎 Thực hiện tìm kiếm trên {len(query_vectors)} phân đoạn...")

    for vec in query_vectors:
        # --- THAY ĐỔI QUAN TRỌNG: Dùng query_points thay vì search ---
        try:
            results = client.query_points(
                collection_name=COLLECTION_NAME,
                query=vec.tolist(),
                limit=top_k
            ).points  # Lưu ý: phải lấy thuộc tính .points

            best_results.extend(results)
        except AttributeError:
            # Fallback phòng trường hợp phiên bản khác
            results = client.search(
                collection_name=COLLECTION_NAME,
                query_vector=vec.tolist(),
                limit=top_k
            )
            best_results.extend(results)
        # -----------------------------------------------------------

    # Sắp xếp và lọc trùng
    best_results.sort(key=lambda x: x.score, reverse=True)

    unique_results = []
    seen_files = set()

    for hit in best_results:
        fname = hit.payload['filename']
        if fname not in seen_files:
            unique_results.append(hit)
            seen_files.add(fname)
        if len(unique_results) >= top_k:
            break

    print(f"\n🏆 TOP {len(unique_results)} KẾT QUẢ TƯƠNG ĐỒNG NHẤT:")
    print("-" * 60)
    print(f"{'TÊN FILE':<30} | {'ĐỘ GIỐNG':<10} | {'ĐÁNH GIÁ'}")
    print("-" * 60)

    for hit in unique_results:
        score = hit.score
        if score > 0.85:
            tag = "🔥 Rất giống"
        elif score > 0.7:
            tag = "✅ Khá giống"
        else:
            tag = "❓ Có nét giống"

        print(f"{hit.payload['filename']:<30} | {score:.2%}    | {tag}")
    print("-" * 60)


if __name__ == "__main__":
    try:
        # Lấy file đầu tiên trong data để test
        files = os.listdir(DATA_DIR)
        if len(files) > 0:
            search(files[0])
        else:
            print("Thư mục data đang trống!")
    except Exception as e:
        print(f"Lỗi: {e}")
    finally:
        # Đóng kết nối để không bị lỗi đỏ sys.meta_path
        client.close()