# Week 3: Machine Learning Projects

This repository contains three comprehensive machine learning projects covering classical ML, deep learning, and natural language processing. Each project demonstrates different aspects of the ML pipeline from data preprocessing to model evaluation.

## 📁 Project Structure

```
week 3/
├── README.md                 # This file
├── streamlit_app.py          # Interactive web app for MNIST digit classification
├── wk3_task1.ipynb          # Classical ML: Iris classification with Decision Tree
├── wk3_task2.ipynb          # Deep Learning: MNIST CNN classifier
├── wk3_task3.ipynb          # NLP: Amazon Reviews NER and sentiment analysis
└── Theoretical.pdf          # Additional theoretical documentation
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Jupyter Notebook or JupyterLab
- pip package manager

### Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd "week 3"
   ```

2. **Install required packages:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn tensorflow spacy streamlit streamlit-drawable-canvas opencv-python pillow
   ```

3. **Download spaCy language model:**
   ```bash
   python -m spacy download en_core_web_sm
   ```

### Running the Projects

#### Task 1: Classical ML (Iris Classification)
```bash
jupyter notebook wk3_task1.ipynb
```
Run all cells to see the complete workflow from data loading to model evaluation.

#### Task 2: Deep Learning (MNIST CNN)
```bash
jupyter notebook wk3_task2.ipynb
```
Execute all cells to train a CNN model achieving >95% accuracy on MNIST digits.

#### Task 3: NLP (Amazon Reviews)
```bash
jupyter notebook wk3_task3.ipynb
```
Run all cells to perform Named Entity Recognition and sentiment analysis on product reviews.

#### Interactive Web App (MNIST Classifier)
```bash
streamlit run streamlit_app.py
```
Opens a web interface where you can draw digits or upload images for real-time classification.

## 📋 Project Descriptions

### Task 1: Classical ML with Scikit-learn
**Dataset:** Iris Species Dataset  
**Model:** Decision Tree Classifier

**Objectives:**
- Preprocess data (handle missing values, encode labels)
- Train a decision tree classifier
- Evaluate using accuracy, precision, and recall metrics
- Visualize decision tree structure and feature importance

**Key Features:**
- Comprehensive data exploration and visualization
- Missing value detection and handling
- Train-test split with proper stratification
- Detailed classification metrics and confusion matrix
- Decision tree visualization

### Task 2: Deep Learning with TensorFlow
**Dataset:** MNIST Handwritten Digits  
**Model:** Convolutional Neural Network (CNN)

**Objectives:**
- Build a CNN architecture for digit classification
- Achieve >95% test accuracy
- Visualize model predictions on sample images
- Analyze model performance with confusion matrices

**Key Features:**
- Multi-layer CNN architecture (Conv2D, MaxPooling, Dropout)
- Data normalization and augmentation techniques
- Training with validation split
- Model evaluation and prediction visualization
- Top-3 predictions with confidence scores

### Task 3: NLP with spaCy
**Dataset:** Amazon Product Reviews  
**Tasks:** Named Entity Recognition (NER) and Sentiment Analysis

**Objectives:**
- Extract product names and brands using NER
- Perform rule-based sentiment analysis
- Visualize extracted entities and sentiment distributions

**Key Features:**
- spaCy NER pipeline for entity extraction
- Custom rule-based sentiment classifier
- Entity visualization with displaCy
- Sentiment distribution analysis
- Product and brand extraction statistics

### Streamlit Web Application
**Interactive MNIST Digit Classifier**

A user-friendly web interface that allows:
- Drawing digits on a canvas
- Uploading digit images
- Using pre-loaded sample images
- Real-time predictions with confidence scores
- Top-3 predictions visualization
- Probability distribution charts

## 🔍 Ethical Considerations

### Potential Biases in ML Models

#### 1. MNIST Digit Classification Model

**Identified Biases:**

- **Cultural Bias in Handwriting Styles:**
  - MNIST dataset primarily contains Western/American handwriting styles
  - Digits written in different cultural contexts (e.g., European "1" vs. American "1") may be misclassified
  - Non-Latin numeral systems are not represented

- **Stylistic Bias:**
  - Model trained on specific handwriting styles may struggle with:
    - Printed vs. cursive digits
    - Different stroke widths and thicknesses
    - Artistic or stylized digit representations
    - Digits written with different tools (pen, marker, stylus)

- **Data Distribution Bias:**
  - Potential class imbalance in training data
  - Some digits (like "1" and "7") may be confused more frequently
  - Background noise and image quality variations

**Mitigation Strategies:**

- **TensorFlow Fairness Indicators:**
  ```python
  # Example: Using TensorFlow Fairness Indicators
  import tensorflow_model_analysis as tfma
  
  # Evaluate model fairness across different digit classes
  fairness_metrics = tfma.FairnessIndicators(
      thresholds=[0.5],
      target_prediction_keys=['predictions']
  )
  
  # Analyze per-class accuracy and identify disparities
  # This helps detect if certain digits are consistently misclassified
  ```
  
  **Benefits:**
  - Monitor accuracy across all 10 digit classes
  - Detect systematic biases (e.g., lower accuracy for certain digits)
  - Track fairness metrics over time
  - Identify underrepresented patterns in predictions

- **Data Augmentation:**
  - Rotate, scale, and translate training images
  - Add noise and variations to improve robustness
  - Include diverse handwriting styles in training data

- **Adversarial Testing:**
  - Test model on digits from different cultural backgrounds
  - Evaluate performance on edge cases and unusual styles
  - Implement confidence thresholds to flag uncertain predictions

#### 2. Amazon Reviews Sentiment Analysis Model

**Identified Biases:**

- **Linguistic Bias:**
  - Rule-based systems may favor certain linguistic patterns
  - Sarcasm and irony are often misclassified
  - Cultural expressions and idioms may not be recognized
  - Non-native English speakers' reviews may be misinterpreted

- **Domain Bias:**
  - Sentiment rules trained on one product category may not generalize
  - Positive/negative indicators vary by product type (e.g., "cheap" is positive for budget items, negative for luxury)
  - Technical jargon and product-specific terminology

- **Polarity Bias:**
  - Rule-based systems may over-rely on explicit positive/negative words
  - Neutral or mixed sentiments are often forced into binary categories
  - Context-dependent sentiment (e.g., "not bad" = positive) may be missed

- **Demographic Bias:**
  - Reviews from different age groups, regions, or backgrounds may use different language patterns
  - Cultural context affects sentiment expression

**Mitigation Strategies:**

- **spaCy's Rule-Based Systems:**
  ```python
  # Example: Enhanced rule-based sentiment with context
  import spacy
  from spacy.matcher import Matcher
  
  nlp = spacy.load("en_core_web_sm")
  
  # Define context-aware rules
  positive_patterns = [
      [{"LOWER": {"IN": ["great", "excellent", "amazing"]}}],
      [{"LOWER": "not"}, {"LOWER": {"IN": ["bad", "terrible"]}}],  # Handles negation
      [{"LOWER": "highly"}, {"LOWER": "recommended"}]
  ]
  
  negative_patterns = [
      [{"LOWER": {"IN": ["terrible", "awful", "disappointing"]}}],
      [{"LOWER": "not"}, {"LOWER": {"IN": ["good", "great"]}}],
      [{"LOWER": "waste"}, {"LOWER": "of"}, {"LOWER": "money"}]
  ]
  
  # Create matcher with context
  matcher = Matcher(nlp.vocab)
  matcher.add("POSITIVE", positive_patterns)
  matcher.add("NEGATIVE", negative_patterns)
  
  # Analyze with context window
  def analyze_sentiment_with_context(text):
      doc = nlp(text)
      matches = matcher(doc)
      
      # Consider context (surrounding words)
      # Weight matches by proximity to product mentions
      # Account for negation and intensifiers
      
      return sentiment_score
  ```
  
  **Benefits:**
  - Handle negation patterns ("not bad" = positive)
  - Context-aware matching reduces false positives
  - Customizable rules for domain-specific terminology
  - Interpretable and transparent decision-making

- **Additional Bias Mitigation:**
  - **Diverse Training Data:** Include reviews from various demographics, regions, and product categories
  - **Sarcasm Detection:** Implement pattern matching for common sarcastic phrases
  - **Confidence Scoring:** Flag low-confidence predictions for human review
  - **Multi-class Sentiment:** Extend beyond binary (positive/negative) to include neutral and mixed sentiments
  - **Regular Auditing:** Periodically review misclassified examples to identify bias patterns

### Best Practices for Bias Mitigation

1. **Diverse Data Collection:** Ensure training data represents various demographics, styles, and contexts
2. **Regular Monitoring:** Continuously evaluate model performance across different subgroups
3. **Transparency:** Document known limitations and biases in model documentation
4. **Human-in-the-Loop:** Implement confidence thresholds and human review for edge cases
5. **Regular Updates:** Retrain models with new, diverse data to reduce bias over time

## 🐛 Troubleshooting Challenge

### Common TensorFlow Errors and Solutions

This section addresses common bugs and errors encountered when working with TensorFlow models, particularly for image classification tasks like MNIST.

#### Error 1: Dimension Mismatch

**Problem:**
```python
# Buggy Code
import tensorflow as tf
from tensorflow.keras import layers

model = tf.keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Loading MNIST data
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Error: Dimension mismatch when training
model.fit(X_train, y_train, epochs=5)  # ❌ Error!
```

**Error Message:**
```
ValueError: Input 0 of layer dense is incompatible with the layer: 
expected axis -1 of input shape to have value 784 but received input with shape (28, 28)
```

**Solution:**
```python
# Fixed Code
import tensorflow as tf
from tensorflow.keras import layers

# Load and preprocess data FIRST
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Reshape images from (28, 28) to (784,) - flatten the 2D array
X_train = X_train.reshape(-1, 784).astype('float32') / 255.0
X_test = X_test.reshape(-1, 784).astype('float32') / 255.0

# Now define model with correct input shape
model = tf.keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',  # Use 'sparse_' for integer labels
    metrics=['accuracy']
)

# Now training will work
model.fit(X_train, y_train, epochs=5, validation_split=0.2)
```

#### Error 2: Incorrect Loss Function

**Problem:**
```python
# Buggy Code
model = tf.keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dense(10, activation='softmax')
])

# Labels are integers (0-9), not one-hot encoded
y_train = [3, 7, 1, 0, 4, ...]  # Integer labels

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',  # ❌ Wrong! Expects one-hot encoded labels
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=5)  # ❌ Error!
```

**Error Message:**
```
ValueError: You are passing a target array of shape (60000, 1) while using 
a loss function (categorical_crossentropy) that expects targets to be in 
one-hot encoded format (60000, 10).
```

**Solution:**
```python
# Option 1: Use sparse_categorical_crossentropy (Recommended for integer labels)
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',  # ✅ Correct for integer labels
    metrics=['accuracy']
)

# Option 2: Convert labels to one-hot encoding
from tensorflow.keras.utils import to_categorical
y_train_onehot = to_categorical(y_train, num_classes=10)
y_test_onehot = to_categorical(y_test, num_classes=10)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',  # ✅ Now correct with one-hot labels
    metrics=['accuracy']
)
model.fit(X_train, y_train_onehot, epochs=5)
```

#### Error 3: Incorrect Input Shape for CNN

**Problem:**
```python
# Buggy Code
model = tf.keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28)),  # ❌ Missing channel dimension
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(10, activation='softmax')
])

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
# X_train shape: (60000, 28, 28) - missing channel dimension

model.fit(X_train, y_train, epochs=5)  # ❌ Error!
```

**Error Message:**
```
ValueError: Input 0 of layer conv2d is incompatible with the layer: 
expected ndim=4, found ndim=3. Full shape received: (None, 28, 28)
```

**Solution:**
```python
# Fixed Code
# Load data
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Reshape to include channel dimension: (samples, height, width, channels)
X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
# Now shape is: (60000, 28, 28, 1)

# Define model with correct input shape
model = tf.keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),  # ✅ Correct
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=5)  # ✅ Now works!
```

#### Error 4: Batch Size Mismatch

**Problem:**
```python
# Buggy Code
model = tf.keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dense(10, activation='softmax')
])

# Inconsistent batch sizes
X_train = X_train[:1000]  # 1000 samples
y_train = y_train[:500]    # 500 samples - ❌ Mismatch!

model.fit(X_train, y_train, epochs=5)  # ❌ Error!
```

**Error Message:**
```
ValueError: Data cardinality is ambiguous:
  x sizes: 1000
  y sizes: 500
```

**Solution:**
```python
# Fixed Code - Ensure matching sizes
X_train = X_train[:1000]
y_train = y_train[:1000]  # ✅ Same size

# Or use proper train-test split
from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

model.fit(X_train, y_train, epochs=5, validation_data=(X_val, y_val))
```

### Debugging Checklist

When encountering TensorFlow errors, check:

1. ✅ **Input Shape:** Does your input data shape match `input_shape` parameter?
2. ✅ **Data Preprocessing:** Have you normalized/reshaped your data correctly?
3. ✅ **Loss Function:** Does your loss function match your label format (one-hot vs. integer)?
4. ✅ **Data Consistency:** Do X and y have the same number of samples?
5. ✅ **Data Types:** Are your arrays the correct dtype (float32 for images)?
6. ✅ **Model Architecture:** Do layer dimensions match (e.g., Dense output size matches next layer input)?

### Quick Debugging Tips

```python
# Print shapes to debug
print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"Model input shape: {model.input_shape}")
print(f"Model output shape: {model.output_shape}")

# Verify data ranges
print(f"X_train min: {X_train.min()}, max: {X_train.max()}")
print(f"y_train unique values: {np.unique(y_train)}")

# Test with a small batch first
model.fit(X_train[:100], y_train[:100], epochs=1, verbose=1)
```

## 📊 Results Summary

- **Task 1 (Iris):** Achieves >95% accuracy with Decision Tree classifier
- **Task 2 (MNIST):** CNN model achieves >98% test accuracy
- **Task 3 (Reviews):** Successfully extracts entities and classifies sentiment with rule-based approach

## 🛠️ Technologies Used

- **Classical ML:** scikit-learn, pandas, numpy
- **Deep Learning:** TensorFlow/Keras
- **NLP:** spaCy
- **Visualization:** matplotlib, seaborn
- **Web App:** Streamlit
- **Image Processing:** OpenCV, PIL

## 📝 Notes

- All notebooks include detailed comments explaining each step
- Models are saved for reuse (e.g., `mnist_model.h5`)
- Random seeds are set for reproducibility
- All projects follow best practices for data preprocessing and model evaluation

## 🤝 Contributing

Feel free to extend these projects by:
- Adding data augmentation techniques
- Experimenting with different model architectures
- Implementing additional evaluation metrics
- Creating more sophisticated sentiment analysis models

## 📄 License

This project is part of an AI specialization course and is intended for educational purposes.

---

**Author:** [Your Name]  
**Date:** 2024  
**Course:** AI Specialization - Week 3

