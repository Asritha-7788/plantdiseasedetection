

import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

IMG_SIZE = 160
CONFIDENCE_THRESHOLD = 70.0

# --------------------------------------------------
# LOAD MODEL AND CLASS NAMES
# --------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "plant_disease_model.keras"
    )

model = load_model()

with open("class_names.json", "r") as f:
    class_names = json.load(f)

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🌿 Plant Disease Detection")

st.markdown(
    """
    Identify plant diseases using a deep learning
    model powered by **MobileNetV2 Transfer Learning**.

    Upload a leaf image to get the top 5 predictions.
    """
)

st.info(
    "Supported plants: Apple, Blueberry, Cherry, Corn, "
    "Grape, Orange, Peach, Bell Pepper, Potato, "
    "Raspberry, Soybean, Squash, Strawberry and Tomato."
)

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a Plant Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    original_image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        original_image,
        caption="Uploaded Leaf Image",
        use_container_width=True
    )

    if st.button(
        "🔍 Detect Disease",
        use_container_width=True
    ):

        with st.spinner("Analyzing leaf image..."):

            # Image preprocessing
            resized_image = original_image.resize(
                (IMG_SIZE, IMG_SIZE)
            )

            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            image_array = (
                tf.keras.applications.mobilenet_v2
                .preprocess_input(image_array)
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Model prediction
            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

            # Top 5 predictions
            top_indices = np.argsort(
                predictions
            )[-5:][::-1]

            predicted_index = int(top_indices[0])

            confidence = float(
                predictions[predicted_index]
            ) * 100

            predicted_class = class_names[
                predicted_index
            ]

        # --------------------------------------------------
        # MAIN PREDICTION RESULT
        # --------------------------------------------------

        st.divider()

        st.subheader("Prediction Result")

        if confidence < CONFIDENCE_THRESHOLD:

            st.warning(
                "⚠️ Uncertain Prediction: The model "
                "cannot confidently identify this image."
            )

            st.write(
                f"Top possible match: **{predicted_class}**"
            )

            st.metric(
                "Top Prediction Score",
                f"{confidence:.2f}%"
            )

            st.caption(
                "This score is not a calibrated probability "
                "of the diagnosis being correct."
            )

        else:

            st.success("Prediction Generated!")

            st.markdown(
                f"### {predicted_class.replace('___', ' - ').replace('_', ' ')}"
            )

            st.metric(
                "Model Confidence Score",
                f"{confidence:.2f}%"
            )

            if "healthy" in predicted_class.lower():

                st.success(
                    "The model predicts that this leaf "
                    "belongs to a healthy category."
                )

            else:

                st.warning(
                    "The model predicts a possible disease. "
                    "Please verify with a plant health expert."
                )

        # --------------------------------------------------
        # TOP 5 PREDICTIONS
        # --------------------------------------------------

        st.divider()

        st.subheader("📊 Top 5 Predictions")

        for rank, index in enumerate(
            top_indices,
            start=1
        ):

            label = class_names[int(index)]

            score = float(
                predictions[index]
            ) * 100

            readable_label = (
                label.replace("___", " - ")
                .replace("_", " ")
            )

            st.write(
                f"**{rank}. {readable_label}**"
            )

            st.progress(
                float(score / 100)
            )

            st.caption(
                f"Model score: {score:.2f}%"
            )

        # --------------------------------------------------
        # DISCLAIMER
        # --------------------------------------------------

        st.divider()

        st.info(
            """
            **Important Note**

            This model was trained on the PlantVillage
            dataset and recognizes 38 categories across
            14 plant species.

            It may misclassify unfamiliar plant species,
            unsupported conditions or real-world images
            that differ from its training data.

            A high confidence score does not guarantee
            a correct diagnosis. Use predictions as
            preliminary guidance, not as a substitute
            for expert assessment.
            """
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Plant Disease Detection | MobileNetV2 | "
    "TensorFlow | Streamlit"
)
