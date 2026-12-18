import io
import json
import re
import uuid
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory

from model import NumberCRNN

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR / "number_crnn.pt"
FEEDBACK_DIR = BASE_DIR / "feedback"
FEEDBACK_IMAGES = FEEDBACK_DIR / "images"
FEEDBACK_INDEX = FEEDBACK_DIR / "labels.jsonl"

HEIGHT = 64
device = torch.device("cpu")
app = Flask(__name__)
model = None


def load_model():
    global model
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Сначала обучи модель через train.py")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )
    model = NumberCRNN().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    print("Собственная нейросеть загружена!")


def prepare_image(image):
    """Преобразует рисунок в тот же формат, который использует train.py."""
    image = image.convert("L")
    array = np.asarray(image)
    mask = array < 210
    ys, xs = np.where(mask)

    if len(xs) == 0:
        raise ValueError("Сначала нарисуй число!")

    pad = max(8, int((ys.max() - ys.min() + 1) * 0.15))
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(image.width, int(xs.max()) + pad + 1)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(image.height, int(ys.max()) + pad + 1)

    crop = image.crop((x0, y0, x1, y1))
    new_h = HEIGHT
    new_w = max(8, int(crop.width * new_h / crop.height))
    crop = crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
    crop = Image.eval(crop, lambda p: 255 - p)

    padded_w = ((new_w + 15 + 3) // 4) * 4
    canvas = Image.new("L", (padded_w, HEIGHT), 0)
    canvas.paste(crop, (7, 0))

    tensor = torch.from_numpy(
        np.asarray(canvas, dtype=np.float32).copy() / 255.0
    )
    return tensor.unsqueeze(0).unsqueeze(0)


def decode(logits):
    ids = logits.argmax(dim=-1).squeeze(0).tolist()
    result = []
    previous = None
    for token in ids:
        if token != previous and token != 10:
            result.append(str(token))
        previous = token
    return "".join(result)


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/status")
def status():
    count = 0
    if FEEDBACK_INDEX.exists():
        with FEEDBACK_INDEX.open("r", encoding="utf-8") as file:
            count = sum(1 for line in file if line.strip())
    return jsonify({"ready": model is not None, "device": str(device), "feedback_count": count})


@app.post("/predict")
def predict():
    if model is None:
        return jsonify({"error": "Модель не загружена"}), 503

    try:
        file = request.files.get("image")
        if file is None:
            return jsonify({"error": "Изображение не получено"}), 400

        image = Image.open(io.BytesIO(file.read())).convert("RGB")
        tensor = prepare_image(image).to(device)
        with torch.no_grad():
            logits = model(tensor)
            prediction = decode(logits)

        if not prediction:
            return jsonify({"error": "Не удалось распознать число"}), 422
        return jsonify({"text": prediction})
    except Exception as error:
        return jsonify({"error": str(error)}), 500


@app.post("/feedback")
def feedback():
    """Сохраняет рисунок и подтверждённую пользователем последовательность цифр."""
    try:
        text = request.form.get("text", "").strip()
        if not re.fullmatch(r"[0-9]{1,12}", text):
            return jsonify({"error": "Введи правильный ответ: от 1 до 12 цифр, без пробелов."}), 400

        file = request.files.get("image")
        if file is None:
            return jsonify({"error": "Изображение не получено"}), 400

        image = Image.open(io.BytesIO(file.read())).convert("RGB")
        # Проверяем, что на изображении действительно есть штрихи.
        prepare_image(image)

        FEEDBACK_IMAGES.mkdir(parents=True, exist_ok=True)
        sample_id = uuid.uuid4().hex
        image_name = f"{sample_id}.png"
        image.save(FEEDBACK_IMAGES / image_name, format="PNG")

        record = {"file": f"images/{image_name}", "text": text}
        with FEEDBACK_INDEX.open("a", encoding="utf-8") as index_file:
            index_file.write(json.dumps(record, ensure_ascii=False) + "\n")

        return jsonify({"saved": True, "text": text})
    except Exception as error:
        return jsonify({"error": str(error)}), 500


if __name__ == "__main__":
    import logging

    logging.getLogger("werkzeug").setLevel(logging.ERROR)

    # Загружаем обученную модель до запуска веб-сервера.
    try:
        load_model()
    except FileNotFoundError:
        print("ОШИБКА: файл number_crnn.pt не найден. Сначала запустите train.bat.")
    except Exception as error:
        print(f"ОШИБКА загрузки модели: {error}")

    print()
    print("================================")
    print("       HandwritingAI")
    print("================================")
    print()
    print("Сервер запущен!")
    print("Адрес: http://127.0.0.1:5000")
    print("Для остановки нажмите Ctrl+C.")
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
