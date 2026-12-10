
import torch
import csv
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights
)

# Configuration
IMAGE_FOLDER = Path.home() / "vessel-test-images"
OUTPUT_FOLDER = Path("test_results")
THRESHOLDS = [0.30, 0.50, 0.70, 0.90]

OUTPUT_FOLDER.mkdir(exist_ok=True)

# Load model
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn(weights=weights)
model.to(device)
model.eval()

categories = weights.meta["categories"]
transform = weights.transforms()

results = []

# Find all test images
images = sorted(
    p for p in IMAGE_FOLDER.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

print(f"Found {len(images)} test images")
print(f"Processing device: {device}")

for image_path in images:

    print(f"\nTesting: {image_path.name}")

    try:
        image = ImageOps.exif_transpose(
            Image.open(image_path)
        ).convert("RGB")
    except Exception as error:
        print(f"Skipping invalid image: {error}")
        continue

    tensor = transform(image).to(device)

    # Measure inference time
    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():
        prediction = model([tensor])[0]

    if device.type == "cuda":
        torch.cuda.synchronize()

    inference_time = time.perf_counter() - start_time

    # Test different confidence thresholds
    for threshold in THRESHOLDS:

        output_image = image.copy()
        draw = ImageDraw.Draw(output_image)
        scores = []

        for box, label, score in zip(
            prediction["boxes"],
            prediction["labels"],
            prediction["scores"]
        ):

            confidence = score.item()
            category = categories[label.item()]

            if category == "boat" and confidence >= threshold:

                coordinates = box.tolist()
                scores.append(confidence)

                draw.rectangle(
                    coordinates,
                    outline="lime",
                    width=4
                )

                draw.text(
                    (coordinates[0],
                     max(0, coordinates[1] - 15)),
                    f"Vessel: {confidence:.1%}",
                    fill="lime"
                )

        count = len(scores)

        average = (
            sum(scores) / count if count else None
        )

        results.append({
            "Image": image_path.name,
            "Threshold": threshold,
            "Vessels Detected": count,
            "Average Confidence": (
                round(average * 100, 2)
                if average is not None else "N/A"
            ),
            "Inference Time (seconds)": round(
                inference_time, 3
            )
        })

        output_name = (
            f"{image_path.stem}_"
            f"threshold_{int(threshold * 100)}.jpg"
        )

        output_image.save(
            OUTPUT_FOLDER / output_name
        )

        print(
            f"Threshold: {threshold:.0%} | "
            f"Vessels: {count} | "
            f"Time: {inference_time:.2f}s"
        )

# Export results to CSV
csv_path = OUTPUT_FOLDER / "evaluation_results.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Image",
            "Threshold",
            "Vessels Detected",
            "Average Confidence",
            "Inference Time (seconds)"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nBatch testing completed!")
print(f"Results saved to: {csv_path}")