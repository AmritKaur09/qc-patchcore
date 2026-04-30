import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import torch
from anomalib.data import Folder, PredictDataset
from anomalib.models import Patchcore
from anomalib.engine import Engine
from torchvision.transforms.v2 import Resize
import cv2
import numpy as np
import sys

# ---------------- CONFIG ----------------
IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else 'dataset/test/defect/sample.jpg'
RAW_THRESHOLD = 33.0
OUTPUT_DIR = 'inspection_results'
MODEL_PATH = 'model.pth'   # changed

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- PAD FUNCTION ----------------
def pad_to_square(image_path, temp_path='inspection_results/temp_square.jpg'):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found")

    h, w = img.shape[:2]

    if h == w:
        return image_path

    max_dim = max(h, w)

    top = (max_dim - h) // 2
    bottom = max_dim - h - top
    left = (max_dim - w) // 2
    right = max_dim - w - left

    padded = cv2.copyMakeBorder(
        img, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=[0, 0, 0]
    )

    cv2.imwrite(temp_path, padded)
    return temp_path

# ---------------- DATASET ----------------
datamodule = Folder(
    name='qc',
    root='dataset',
    normal_dir='train/normal_aug',
    abnormal_dir='test/defect',
    normal_test_dir='test/normal',
    val_split_ratio=0.2,
    train_batch_size=8,
    eval_batch_size=8,
    num_workers=0,
    augmentations=Resize((256, 256))
)

# ---------------- MODEL ----------------
model = Patchcore()
engine = Engine(accelerator='cpu', devices=1, max_epochs=1)

# ---------------- TRAIN OR LOAD ----------------
if not os.path.exists(MODEL_PATH):
    print("Training model (first time)...")
    engine.fit(model=model, datamodule=datamodule)

    # ✅ SAVE MODEL (FIXED)
    torch.save(model.state_dict(), MODEL_PATH)

else:
    print("Loading saved model...")

    # ✅ LOAD MODEL (FIXED)
    model.load_state_dict(torch.load(MODEL_PATH))

model.eval()
model.post_processor.enable_normalization = False

# ---------------- PREPROCESS ----------------
square_img = pad_to_square(IMAGE_PATH)

dataset = PredictDataset(path=square_img, image_size=(256, 256))
predictions = engine.predict(model=model, dataset=dataset)

# ---------------- RESULT ----------------
for batch in predictions:

    score = batch.anomaly_map.max().item()
    is_defect = score > RAW_THRESHOLD

    label = "DEFECTED" if is_defect else "NORMAL"
    action = "REJECT" if is_defect else "ACCEPT"

    orig = cv2.imread(square_img)
    h, w = orig.shape[:2]
    result = orig.copy()

    heatmap = batch.anomaly_map[0].cpu().numpy()
    heatmap_resized = cv2.resize(heatmap, (w, h))

    _, _, _, max_loc = cv2.minMaxLoc(heatmap_resized)

    if is_defect:
        cv2.circle(result, max_loc, 30, (0, 0, 255), 3)
        cv2.putText(result, "DEFECTED", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    else:
        cv2.putText(result, "NORMAL", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    cv2.putText(result, f"Score: {round(score,2)}",
                (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    filename = os.path.basename(IMAGE_PATH).split('.')[0]

    cv2.imwrite(f"{OUTPUT_DIR}/{filename}_result.jpg", result)

    print("========== RESULT ==========")
    print("Image :", filename)
    print("Score :", round(score, 2))
    print("Result:", label)
    print("Action:", action)
    print("============================")

# cleanup
temp_path = os.path.join(OUTPUT_DIR, "temp_square.jpg")
if os.path.exists(temp_path):
    os.remove(temp_path)