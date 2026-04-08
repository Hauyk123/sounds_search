import os
import librosa
import numpy as np
import glob
import time
import shutil
from qdrant_client import QdrantClient
from qdrant_client.http import models

# --- CẤU HÌNH ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DB_PATH = os.path.join(BASE_DIR, 'qdrant_db')

COLLECTION_NAME = "engine_sounds"
# Vector 95 chiều (Phiên bản Pro)
VECTOR_SIZE = 95


def extract_features(file_path):
    """Trích xuất đặc trưng nâng cao (Giữ nguyên logic cũ)"""
    try:
        y, sr = librosa.load(file_path, sr=22050, duration=10)
        y, _ = librosa.effects.trim(y, top_db=20)

        if len(y) < 2048: return None

        features = []
        # A. MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        features.append(np.mean(mfcc, axis=1))
        features.append(np.std(mfcc, axis=1))

        # B. Spectral Contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features.append(np.mean(contrast, axis=1))
        features.append(np.std(contrast, axis=1))

        # C. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)
        features.append([np.mean(zcr)])

        final_vector = np.concatenate(features)
        norm = np.linalg.norm(final_vector)
        if norm == 0: return final_vector
        return final_vector / norm

    except Exception as e:
        print(f"❌ Lỗi file {os.path.basename(file_path)}: {e}")
        return None


def ingest_data():
    # --- SỬA LỖI Ở ĐÂY: Xóa DB trước khi khởi tạo client ---
    if os.path.exists(DB_PATH):
        print("⚠️  Phát hiện DB cũ. Đang xóa để cập nhật cấu trúc mới...")
        try:
            shutil.rmtree(DB_PATH)
            print("   ✅ Đã xóa thành công.")
        except PermissionError:
            print("   ❌ Không thể xóa (File đang bị khóa). Bạn hãy tắt VS Code và thử lại.")
            return

    # Sau khi xóa xong mới bắt đầu kết nối -> Không còn bị lỗi khóa file
    print(f"🚀 Đang khởi tạo Qdrant tại: {DB_PATH}")
    client = QdrantClient(path=DB_PATH)

    if client.collection_exists(collection_name=COLLECTION_NAME):
        client.delete_collection(collection_name=COLLECTION_NAME)

        # Tạo mới lại từ đầu
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        ),
    )

    audio_files = glob.glob(os.path.join(DATA_DIR, "*.wav"))
    print(f"📂 Tìm thấy {len(audio_files)} file. Bắt đầu trích xuất...")

    batch_points = []
    batch_size = 50

    for i, file_path in enumerate(audio_files):
        filename = os.path.basename(file_path)
        vector = extract_features(file_path)

        if vector is not None:
            if len(vector) != VECTOR_SIZE:
                continue

            point = models.PointStruct(
                id=i,
                vector=vector.tolist(),
                payload={"filename": filename}
            )
            batch_points.append(point)

        if (i + 1) % 10 == 0:
            print(f"   ⏳ Đang xử lý: {i + 1}/{len(audio_files)}...", end='\r')

        if len(batch_points) >= batch_size or i == len(audio_files) - 1:
            client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
            batch_points = []

    print(f"\n🎉 HOÀN TẤT! Hệ thống đã được nâng cấp độ chính xác.")

    # Đóng kết nối để tránh lỗi sys.meta_path
    client.close()


if __name__ == "__main__":
    ingest_data()