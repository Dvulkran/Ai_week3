

# ==========================================
# MNIST Digit Classifier - Streamlit Web App
# ==========================================
# Save this file as: app.py
# Run with: streamlit run app.py
# ==========================================

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import cv2
import matplotlib.pyplot as plt
from streamlit_drawable_canvas import st_canvas
import io

# Page configuration
st.set_page_config(
    page_title="MNIST Digit Classifier",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        padding: 10px;
        border-radius: 10px;
    }
    .prediction-box {
        background-color: #e3f2fd;
        padding: 20px;
        border-radius: 10px;
        border: 2px solid #2196F3;
        text-align: center;
    }
    .confidence-box {
        background-color: #fff3e0;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# Load or Train Model
# ==========================================

@st.cache_resource
def load_model():
    """Load pre-trained model or train a new one"""
    try:
        # Try to load existing model
        model = tf.keras.models.load_model('mnist_model.h5')
        st.sidebar.success("✓ Pre-trained model loaded!")
    except:
        st.sidebar.info("Training new model... This may take a minute.")

        # Load MNIST data
        (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

        # Preprocess
        X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
        X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

        # Build model
        model = tf.keras.models.Sequential([
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(10, activation='softmax')
        ])

        # Compile
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # Train
        model.fit(X_train, y_train, epochs=5, batch_size=128,
                 validation_split=0.1, verbose=0)

        # Evaluate
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

        # Save model
        model.save('mnist_model.h5')

        st.sidebar.success(f"✓ Model trained! Test Accuracy: {test_acc*100:.2f}%")

    return model

# ==========================================
# Image Preprocessing Functions
# ==========================================

def preprocess_image(image):
    """Preprocess uploaded or drawn image for model prediction"""
    # Convert to grayscale
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Resize to 28x28
    image = cv2.resize(image, (28, 28))

    # Invert if needed (MNIST has white digits on black background)
    if np.mean(image) > 127:
        image = 255 - image

    # Normalize
    image = image.astype('float32') / 255.0

    # Reshape for model
    image = image.reshape(1, 28, 28, 1)

    return image

def preprocess_canvas_image(canvas_data):
    """Preprocess image drawn on canvas"""
    if canvas_data is not None and canvas_data.image_data is not None:
        # Get image data
        img = canvas_data.image_data

        # Convert to grayscale
        img_gray = cv2.cvtColor(img.astype('uint8'), cv2.COLOR_RGBA2GRAY)

        # Find bounding box of drawn content
        coords = cv2.findNonZero(img_gray)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)

            # Add padding
            padding = 20
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(img_gray.shape[1] - x, w + 2*padding)
            h = min(img_gray.shape[0] - y, h + 2*padding)

            # Crop to bounding box
            img_cropped = img_gray[y:y+h, x:x+w]

            # Make it square
            max_dim = max(w, h)
            square_img = np.zeros((max_dim, max_dim), dtype=np.uint8)
            y_offset = (max_dim - h) // 2
            x_offset = (max_dim - w) // 2
            square_img[y_offset:y_offset+h, x_offset:x_offset+w] = img_cropped

            # Resize to 28x28
            img_resized = cv2.resize(square_img, (28, 28))

            # Normalize
            img_normalized = img_resized.astype('float32') / 255.0

            # Reshape for model
            img_final = img_normalized.reshape(1, 28, 28, 1)

            return img_final, img_resized

    return None, None

# ==========================================
# Prediction Function
# ==========================================

def make_prediction(model, image):
    """Make prediction and return results"""
    predictions = model.predict(image, verbose=0)
    predicted_digit = np.argmax(predictions[0])
    confidence = predictions[0][predicted_digit] * 100

    # Get top 3 predictions
    top_3_indices = np.argsort(predictions[0])[-3:][::-1]
    top_3_probs = predictions[0][top_3_indices] * 100

    return predicted_digit, confidence, predictions[0], top_3_indices, top_3_probs

# ==========================================
# Main App
# ==========================================

def main():
    # Header
    st.title("🔢 MNIST Handwritten Digit Classifier")
    st.markdown("### Deep Learning Model for Digit Recognition")
    st.markdown("---")

    # Load model
    model = load_model()

    # Sidebar
    st.sidebar.title("📊 About")
    st.sidebar.info("""
    This application uses a Convolutional Neural Network (CNN)
    trained on the MNIST dataset to recognize handwritten digits (0-9).

    **Model Architecture:**
    - 3 Convolutional layers
    - 2 MaxPooling layers
    - 2 Dropout layers
    - 2 Dense layers
    - Softmax output (10 classes)

    **Performance:**
    - Training Accuracy: >98%
    - Test Accuracy: >98%
    """)

    st.sidebar.markdown("---")
    st.sidebar.title("🎨 How to Use")
    st.sidebar.markdown("""
    1. Choose input method (Draw or Upload)
    2. Draw a digit or upload an image
    3. Click 'Predict' button
    4. View results and confidence scores
    """)

    # Main content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📝 Input Method")

        input_method = st.radio(
            "Choose how to input digit:",
            ["Draw on Canvas", "Upload Image", "Use Sample Images"],
            horizontal=True
        )

        if input_method == "Draw on Canvas":
            st.markdown("**Draw a digit below:**")

            # Canvas for drawing
            canvas_result = st_canvas(
                fill_color="rgba(255, 255, 255, 0)",
                stroke_width=20,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=280,
                width=280,
                drawing_mode="freedraw",
                key="canvas",
            )

            col_a, col_b = st.columns(2)
            with col_a:
                predict_button = st.button("🎯 Predict Digit", type="primary")
            with col_b:
                clear_button = st.button("🗑️ Clear Canvas")

            if predict_button and canvas_result.image_data is not None:
                processed_img, display_img = preprocess_canvas_image(canvas_result)

                if processed_img is not None:
                    # Make prediction
                    digit, conf, all_probs, top_3_idx, top_3_probs = make_prediction(model, processed_img)

                    # Store in session state
                    st.session_state.prediction = digit
                    st.session_state.confidence = conf
                    st.session_state.all_probs = all_probs
                    st.session_state.top_3_idx = top_3_idx
                    st.session_state.top_3_probs = top_3_probs
                    st.session_state.display_img = display_img
                else:
                    st.warning("⚠️ Please draw a digit first!")

        elif input_method == "Upload Image":
            st.markdown("**Upload an image of a handwritten digit:**")

            uploaded_file = st.file_uploader(
                "Choose an image file",
                type=['png', 'jpg', 'jpeg'],
                help="Upload a clear image of a single digit"
            )

            if uploaded_file is not None:
                # Load and display image
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", width=280)

                if st.button("🎯 Predict Digit", type="primary"):
                    # Convert to numpy array
                    img_array = np.array(image)

                    # Preprocess
                    processed_img = preprocess_image(img_array)

                    # Make prediction
                    digit, conf, all_probs, top_3_idx, top_3_probs = make_prediction(model, processed_img)

                    # Store in session state
                    st.session_state.prediction = digit
                    st.session_state.confidence = conf
                    st.session_state.all_probs = all_probs
                    st.session_state.top_3_idx = top_3_idx
                    st.session_state.top_3_probs = top_3_probs
                    st.session_state.display_img = processed_img.reshape(28, 28)

        else:  # Sample Images
            st.markdown("**Select a sample digit to test:**")

            # Load some MNIST test samples
            (_, _), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

            # Display sample images in a grid
            sample_indices = [1, 3, 5, 2, 18, 4, 15, 11, 0, 61]

            cols = st.columns(5)
            selected_sample = None

            for i, idx in enumerate(sample_indices):
                with cols[i % 5]:
                    if st.button(f"Sample {i+1}", key=f"sample_{i}"):
                        selected_sample = idx
                    st.image(X_test[idx], width=50, caption=f"Digit: {y_test[idx]}")

            if selected_sample is not None or 'selected_sample' in st.session_state:
                if selected_sample is not None:
                    st.session_state.selected_sample = selected_sample

                idx = st.session_state.selected_sample

                st.markdown("**Selected Sample:**")
                st.image(X_test[idx], width=200)
                st.info(f"Actual Label: {y_test[idx]}")

                if st.button("🎯 Predict Digit", type="primary"):
                    # Preprocess
                    processed_img = X_test[idx].reshape(1, 28, 28, 1).astype('float32') / 255.0

                    # Make prediction
                    digit, conf, all_probs, top_3_idx, top_3_probs = make_prediction(model, processed_img)

                    # Store in session state
                    st.session_state.prediction = digit
                    st.session_state.confidence = conf
                    st.session_state.all_probs = all_probs
                    st.session_state.top_3_idx = top_3_idx
                    st.session_state.top_3_probs = top_3_probs
                    st.session_state.display_img = X_test[idx]
                    st.session_state.actual_label = y_test[idx]

    with col2:
        st.subheader("🎯 Prediction Results")

        if 'prediction' in st.session_state:
            # Main prediction
            st.markdown(f"""
            <div class="prediction-box">
                <h1 style="font-size: 80px; margin: 0; color: #2196F3;">
                    {st.session_state.prediction}
                </h1>
                <h3 style="color: #666;">Predicted Digit</h3>
                <p style="font-size: 24px; color: #4CAF50; margin: 10px 0;">
                    Confidence: {st.session_state.confidence:.2f}%
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Check if correct (for sample images)
            if 'actual_label' in st.session_state:
                if st.session_state.prediction == st.session_state.actual_label:
                    st.success("✓ Correct Prediction!")
                else:
                    st.error(f"✗ Incorrect. Actual digit was {st.session_state.actual_label}")

            st.markdown("---")

            # Top 3 predictions
            st.markdown("**Top 3 Predictions:**")
            for i, (idx, prob) in enumerate(zip(st.session_state.top_3_idx,
                                               st.session_state.top_3_probs), 1):
                st.markdown(f"""
                <div class="confidence-box">
                    <strong style="font-size: 20px;">#{i}: Digit {idx}</strong>
                    <br>
                    <span style="font-size: 16px;">Confidence: {prob:.2f}%</span>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")

            # Probability distribution
            st.markdown("**Probability Distribution:**")
            fig, ax = plt.subplots(figsize=(10, 4))
            bars = ax.bar(range(10), st.session_state.all_probs * 100,
                         color=['#4CAF50' if i == st.session_state.prediction else '#2196F3'
                               for i in range(10)])
            ax.set_xlabel('Digit', fontsize=12)
            ax.set_ylabel('Confidence (%)', fontsize=12)
            ax.set_title('Confidence for Each Digit Class', fontsize=14, fontweight='bold')
            ax.set_xticks(range(10))
            ax.set_ylim([0, 100])
            ax.grid(axis='y', alpha=0.3)

            # Add value labels on bars
            for i, bar in enumerate(bars):
                height = bar.get_height()
                if height > 5:
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.1f}%',
                           ha='center', va='bottom', fontsize=9)

            st.pyplot(fig)

            # Processed image
            if 'display_img' in st.session_state:
                st.markdown("**Processed Input (28x28):**")
                fig2, ax2 = plt.subplots(figsize=(3, 3))
                ax2.imshow(st.session_state.display_img, cmap='gray')
                ax2.axis('off')
                ax2.set_title('Model Input', fontsize=12, fontweight='bold')
                st.pyplot(fig2)

        else:
            st.info("👆 Draw or upload a digit to see predictions here!")

            # Show example
            st.markdown("**Example Output:**")
            st.image("https://via.placeholder.com/300x400/e3f2fd/2196F3?text=Prediction+Results+Will+Appear+Here",
                    use_container_width=True)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>Built with Streamlit & TensorFlow | MNIST Digit Classifier v1.0</p>
        <p>Model achieves 98%+ accuracy on test set</p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# Run App
# ==========================================

if __name__ == "__main__":
    main()