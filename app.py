
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights
)

# Page configuration
st.set_page_config(
    page_title="Maritime Vessel Detection",
    page_icon="🚢",
    layout="wide"
)

# Application header
st.title("🚢 AI-Powered Maritime Vessel Detection")

st.markdown(
    """
    A computer vision application that detects vessels
    in maritime images using deep learning and PyTorch.
    """
)

# Select processing device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load pretrained model
@st.cache_resource
def load_model():
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT

    model = fasterrcnn_resnet50_fpn(weights=weights)
    model.to(device)
    model.eval()

    return model, weights


model, weights = load_model()
categories = weights.meta["categories"]

# Sidebar settings
st.sidebar.header("Detection Settings")

threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)

st.sidebar.info(f"Processing device: {device}")

st.sidebar.markdown("### Model Information")
st.sidebar.write("Model: Faster R-CNN")
st.sidebar.write("Backbone: ResNet-50")
st.sidebar.write("Framework: PyTorch")
st.sidebar.write("Training Dataset: COCO")

# Image upload
uploaded_file = st.file_uploader(
    "Upload a maritime image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Load and preprocess image
    image = ImageOps.exif_transpose(
        Image.open(uploaded_file)
    ).convert("RGB")

    result_image = image.copy()

    transform = weights.transforms()
    image_tensor = transform(image).to(device)

    # Run object detection
    with st.spinner("Analyzing image..."):
        with torch.inference_mode():
            prediction = model([image_tensor])[0]

    # Prepare detection results
    draw = ImageDraw.Draw(result_image)
    confidence_scores = []
    detection_results = []

    for box, label, score in zip(
        prediction["boxes"],
        prediction["labels"],
        prediction["scores"]
    ):

        category = categories[label.item()]
        confidence = score.item()

        # Filter vessel detections
        if category == "boat" and confidence >= threshold:

            coordinates = box.tolist()

            # Draw bounding box
            draw.rectangle(
                coordinates,
                outline="lime",
                width=4
            )

            # Display confidence label
            label_text = f"Vessel: {confidence:.1%}"

            draw.text(
                (
                    coordinates[0],
                    max(0, coordinates[1] - 15)
                ),
                label_text,
                fill="lime"
            )

            confidence_scores.append(confidence)

            detection_results.append({
                "Vessel ID": len(confidence_scores),
                "Object": category,
                "Confidence": f"{confidence:.2%}"
            })

    # Calculate summary metrics
    vessel_count = len(confidence_scores)

    average_confidence = (
        sum(confidence_scores) / vessel_count
        if vessel_count > 0 else 0
    )

    # Display metrics
    st.subheader("Detection Summary")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Vessels Detected",
        vessel_count
    )

    metric2.metric(
        "Average Confidence",
        f"{average_confidence:.1%}"
        if vessel_count else "N/A"
    )

    metric3.metric(
        "Confidence Threshold",
        f"{threshold:.0%}"
    )

    # Display original and processed images
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detection Results")
        st.image(result_image, use_container_width=True)

    # Display detailed results
    if detection_results:

        st.success(
            f"{vessel_count} vessel(s) detected."
        )

        st.subheader("Detailed Detection Results")

        st.dataframe(
            detection_results,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning(
            "No vessels detected above the selected "
            "confidence threshold."
        )

else:
    st.info(
        "Upload a maritime image to begin vessel detection."
    )

# Application footer
st.divider()

st.markdown(
    """
    ### About This Project

    This application demonstrates the integration of
    deep learning and software development for
    maritime computer vision applications.

    **Technologies:** Python, PyTorch, Torchvision,
    Faster R-CNN, Streamlit and Pillow.

    **Limitation:** The model uses pretrained COCO
    weights and has not been fine-tuned on a dedicated
    maritime dataset.
    """
)