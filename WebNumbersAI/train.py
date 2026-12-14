import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import MNIST

from model import NumberCRNN

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FEEDBACK_DIR = BASE_DIR / "feedback"
FEEDBACK_INDEX = FEEDBACK_DIR / "labels.jsonl"
MODEL_PATH = BASE_DIR / "number_crnn.pt"

HEIGHT = 64
BLANK = 10


def get_device():
    # CPU выбран как наиболее совместимый вариант для CTCLoss на macOS.
    return torch.device("cpu")


def prepare_feedback_image(image):
    """Точно повторяет препроцессинг рисунка в app.py."""
    image = image.convert("L")
    array = np.asarray(image)
    mask = array < 210
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Пустое изображение в пользовательских примерах")

    pad = max(8, int((ys.max() - ys.min() + 1) * 0.15))
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(image.width, int(xs.max()) + pad + 1)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(image.height, int(ys.max()) + pad + 1)
    crop = image.crop((x0, y0, x1, y1))

    new_w = max(8, int(crop.width * HEIGHT / crop.height))
    crop = crop.resize((new_w, HEIGHT), Image.Resampling.LANCZOS)
    crop = Image.eval(crop, lambda p: 255 - p)
    padded_w = ((new_w + 15 + 3) // 4) * 4
    canvas = Image.new("L", (padded_w, HEIGHT), 0)
    canvas.paste(crop, (7, 0))
    array = np.asarray(canvas, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).unsqueeze(0), canvas.width


class NumberDataset(Dataset):
    def __init__(self, mnist, samples=8000, max_digits=8):
        self.mnist = mnist
        self.samples = samples
        self.max_digits = max_digits
        self.by_digit = {d: [] for d in range(10)}
        for i, (_, label) in enumerate(mnist):
            self.by_digit[int(label)].append(i)

        self.feedback = []
        if FEEDBACK_INDEX.exists():
            with FEEDBACK_INDEX.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                        label = item["text"]
                        image_path = (FEEDBACK_DIR / item["file"]).resolve()
                        if not label.isdigit() or not image_path.is_file():
                            continue
                        # Не позволяем путям из индекса выходить из папки feedback.
                        image_path.relative_to(FEEDBACK_DIR.resolve())
                        self.feedback.append((image_path, [int(c) for c in label]))
                    except (ValueError, KeyError, json.JSONDecodeError) as error:
                        print(f"Пропущена запись feedback, строка {line_number}: {error}")

    def __len__(self):
        return self.samples

    def make_synthetic(self):
        count = random.randint(1, self.max_digits)
        labels = [random.randint(0, 9) for _ in range(count)]
        pieces = []

        for digit in labels:
            idx = random.choice(self.by_digit[digit])
            image, _ = self.mnist[idx]
            target_h = random.randint(39, 57)
            target_w = max(12, int(image.width * target_h / image.height))
            image = image.resize((target_w, target_h), Image.Resampling.BILINEAR)
            image = image.rotate(
                random.uniform(-7, 7),
                resample=Image.Resampling.BICUBIC,
                expand=True,
                fillcolor=0,
            )
            pieces.append(image)

        gaps = [random.randint(0, 9) for _ in range(count - 1)]
        total_w = sum(image.width for image in pieces) + sum(gaps)
        canvas = Image.new("L", (total_w + 8, HEIGHT), 0)
        x = 4
        for i, image in enumerate(pieces):
            y = (HEIGHT - image.height) // 2
            canvas.paste(image, (x, y))
            x += image.width
            if i < len(gaps):
                x += gaps[i]

        if random.random() < 0.12:
            canvas = canvas.filter(ImageFilter.GaussianBlur(0.3))
        array = np.asarray(canvas, dtype=np.float32).copy() / 255.0
        return torch.from_numpy(array).unsqueeze(0), labels, canvas.width

    def make_feedback(self):
        path, labels = random.choice(self.feedback)
        with Image.open(path) as image:
            tensor, width = prepare_feedback_image(image.copy())
        return tensor, labels, width

    def __getitem__(self, index):
        # При наличии примеров пользователя примерно 35% выборок — его рисунки.
        if self.feedback and random.random() < 0.35:
            return self.make_feedback()
        return self.make_synthetic()


def collate(batch):
    max_w = max(item[2] for item in batch)
    max_w = math.ceil(max_w / 4) * 4
    images, targets, widths, lengths = [], [], [], []

    for image, label, width in batch:
        padded = torch.zeros((1, HEIGHT, max_w))
        padded[:, :, :width] = image
        images.append(padded)
        targets.append(torch.tensor(label, dtype=torch.long))
        widths.append(width // 4)
        lengths.append(len(label))

    return (
        torch.stack(images),
        torch.cat(targets),
        torch.tensor(widths, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
    )


def main():
    device = get_device()
    print("================================")
    print(" HANDWRITING AI 5.0 — ОБУЧЕНИЕ")
    print("================================")
    print("Устройство:", device)
    print("Загрузка MNIST...")

    mnist = MNIST(str(DATA_DIR), train=True, download=True)
    dataset = NumberDataset(mnist, samples=8000, max_digits=8)
    print(f"Сохранённых пользовательских примеров: {len(dataset.feedback)}")

    model = NumberCRNN().to(device)
    if MODEL_PATH.exists():
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        learning_rate = 0.0001
        print("Найдена number_crnn.pt — продолжаем обучение с прежних весов.")
    else:
        learning_rate = 0.001
        print("Существующей модели нет — выполняется первоначальное обучение.")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.00001
    )
    criterion = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
    )

    epochs = 5 if dataset.feedback else 8
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(loader):
            images, targets, input_lengths, target_lengths = batch
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            logits = logits.log_softmax(2).transpose(0, 1)
            loss = criterion(logits, targets, input_lengths, target_lengths)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

            if step % 50 == 0:
                print(
                    f"Эпоха {epoch + 1}/{epochs} | Шаг {step}/{len(loader)} | "
                    f"Ошибка: {loss.item():.4f}"
                )

        average = total_loss / max(1, len(loader))
        print(f"Эпоха {epoch + 1} завершена. Средняя ошибка: {average:.4f}")
        temp_path = MODEL_PATH.with_suffix(".tmp")
        torch.save(
            {"state_dict": model.state_dict(), "height": HEIGHT, "blank": BLANK},
            temp_path,
        )
        temp_path.replace(MODEL_PATH)
        print("Модель сохранена!")

    print("==============================")
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("==============================")


if __name__ == "__main__":
    main()
