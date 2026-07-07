# 🧠 Named Entity Recognition using Simple RNN (Many-to-Many)

## 📖 Overview

This project demonstrates **Named Entity Recognition (NER)** using a **Simple Recurrent Neural Network (SimpleRNN)**. It is an example of a **Many-to-Many RNN**, where each input word in a sentence is assigned a corresponding entity tag.

The application is developed using **TensorFlow**, **Keras**, and **Streamlit**, providing an interactive interface for predicting named entities in user-entered sentences.

---

## 🚀 Features

- Many-to-Many RNN using SimpleRNN
- Automatic model training if no saved model exists
- Tokenization and sequence padding
- Predicts entity tags for every word in a sentence
- Interactive Streamlit web interface
- Saves trained model and tokenizer for future predictions

---

## 📂 Dataset

**Dataset Name:** `NER dataset.csv`

### Dataset Columns

| Column | Description |
|---------|-------------|
| Sentence # | Sentence Identifier |
| Word | Input Word |
| POS | Part of Speech |
| Tag | Named Entity Label |

### Example Dataset

| Sentence # | Word | POS | Tag |
|------------|------|-----|------|
| Sentence: 1 | John | NNP | B-per |
| Sentence: 1 | lives | VBZ | O |
| Sentence: 1 | in | IN | O |
| Sentence: 1 | Hyderabad | NNP | B-geo |

---

## 🧠 Model Architecture

- Embedding Layer
- SimpleRNN Layer (`return_sequences=True`)
- TimeDistributed Dense Layer
- Softmax Output Layer

---

## 🛠 Technologies Used

- Python
- TensorFlow
- Keras
- Streamlit
- Pandas
- NumPy
- Scikit-learn

---

## 📁 Project Structure

```
Many-to-Many-RNN/
│
├── app.py
├── NER dataset.csv
├── ner_model.keras
├── word_tokenizer.pkl
├── tag_encoder.pkl
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/your-username/Many-to-Many-RNN.git
```

### Navigate to Project Folder

```bash
cd Many-to-Many-RNN
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

---

## 💻 How It Works

1. Load the NER dataset.
2. Group words into complete sentences.
3. Convert words into numerical sequences.
4. Encode entity tags.
5. Pad all sequences to equal length.
6. Train the SimpleRNN model.
7. Save the trained model.
8. Predict entity tags for user-entered sentences.

---

## 📝 Example

### Input

```
John lives in Hyderabad.
```

### Output

| Word | Predicted Tag |
|------|---------------|
| John | B-per |
| lives | O |
| in | O |
| Hyderabad | B-geo |

---

## 📈 Future Improvements

- Improve accuracy using LSTM or BiLSTM
- Add CRF layer for better sequence labeling
- Deploy the application online
- Support custom datasets
- Visualize prediction confidence

---

## 👩‍💻 Author

Developed as a **Many-to-Many RNN** project using **TensorFlow**, **Keras**, and **Streamlit**.