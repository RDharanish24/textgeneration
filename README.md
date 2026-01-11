# ✍️ Shakespeare Text Generation using LSTM (TensorFlow)

This project implements a character-level text generation model using LSTM (Long Short-Term Memory) networks trained on the works of William Shakespeare.
The model learns character patterns and generates new Shakespeare-style text.

# 📌 Dataset

Source: Shakespeare text corpus

Download: Automatically fetched from TensorFlow

https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt


Only a subset of the text is used to reduce training time:

text = text[100000:500000]

## 🛠️ Technologies Used

Python

TensorFlow / Keras

NumPy

## 📂 Project Structure
```
├── textgeneration.py      # LSTM model & text generation
├── requirements.txt        # Required libraries
└── README.md               # Project documentation
```

### 🔍 How the Project Works
##### 1️⃣ Text Preprocessing

Convert text to lowercase

Extract unique characters

Create character-to-index and index-to-character mappings

Use 40-character sequences to predict the next character

seq_length = 40
step_size = 3

##### 2️⃣ One-Hot Encoding

Input shape: (samples, 40, number_of_characters)

Output: next character (one-hot encoded)

### 🧠 Model Architecture
```
Input (40 characters)
↓
LSTM (512 units)
↓
Dense (number of characters)
↓
Softmax
```

### 🔧 Compilation

Loss: Categorical Crossentropy

Optimizer: RMSprop (learning rate = 0.01)

### 🏋️ Model Training
model.fit(x, y, batch_size=256, epochs=10)


Batch size: 256

Epochs: 10

### 🎲 Text Generation

Text is generated using temperature sampling, which controls creativity:

Temperature	Behavior
```
0.2	Conservative, repetitive
0.6	Balanced
1.0	Creative, unpredictable
print(generate_text(300, 0.2))
print(generate_text(300, 0.6))
print(generate_text(300, 1.0))
```

### 🖨️ Sample Output
to be or not to be that is the question
whether tis nobler in the mind to suffer...


(Generated text will vary each run)

## 📦 Installation
1️⃣ Install dependencies
```
pip install -r requirements.txt
```

2️⃣ Run the script
```
python text
generation.py
```

## 📈 Possible Improvements

Add Dropout layers to reduce overfitting

Train for more epochs

Save & reload trained model

Use GRU or Transformer models

Train on full Shakespeare dataset

## 📚 Learning Outcomes

By completing this project, you will understand:

Character-level text modeling

LSTM sequence learning

One-hot encoding

Temperature-based sampling

Text generation using neural networks