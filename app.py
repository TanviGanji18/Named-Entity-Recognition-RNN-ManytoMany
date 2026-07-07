# ==========================================================
# RNN Practical (Many-to-Many)
# Named Entity Recognition using Simple RNN
# Dataset : NER dataset.csv
# ==========================================================

# Import Libraries

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, TimeDistributed
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical

# ==========================================================
# Configuration
# ==========================================================

MODEL = "ner_model.keras"
TOKENIZER = "word_tokenizer.pkl"
TAG_ENCODER = "tag_encoder.pkl"

MAX_WORDS = 10000
MAX_LEN = 50

# ==========================================================
# Train Model
# ==========================================================

def train_model():

    print("Loading Dataset...")

    df = pd.read_csv("NER dataset.csv", encoding="latin1")

    df = df.fillna(method="ffill")

    # ======================================================
    # Group words into sentences
    # ======================================================

    sentences = []

    tags = []

    current_sentence = []

    current_tags = []

    previous = df.iloc[0]["Sentence #"]

    for _, row in df.iterrows():

        if row["Sentence #"] != previous:

            sentences.append(current_sentence)
            tags.append(current_tags)

            current_sentence = []
            current_tags = []

            previous = row["Sentence #"]

        current_sentence.append(str(row["Word"]).lower())
        current_tags.append(str(row["Tag"]))

    sentences.append(current_sentence)
    tags.append(current_tags)

    print("Total Sentences :", len(sentences))

    # ======================================================
    # Tokenizer
    # ======================================================

    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        lower=True,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts(sentences)

    sequences = tokenizer.texts_to_sequences(sentences)

    X = pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post"
    )

    # ======================================================
    # Encode Tags
    # ======================================================

    unique_tags = sorted(list(set(tag for sentence in tags for tag in sentence)))

    tag2idx = {t:i+1 for i,t in enumerate(unique_tags)}

    idx2tag = {i+1:t for i,t in enumerate(unique_tags)}

    y = []

    for sentence in tags:

        temp = []

        for tag in sentence:

            temp.append(tag2idx[tag])

        y.append(temp)

    y = pad_sequences(
        y,
        maxlen=MAX_LEN,
        padding="post"
    )

    y = to_categorical(
        y,
        num_classes=len(tag2idx)+1
    )

    # ======================================================
    # Save Files
    # ======================================================

    with open(TOKENIZER,"wb") as f:
        pickle.dump(tokenizer,f)

    with open(TAG_ENCODER,"wb") as f:
        pickle.dump(idx2tag,f)

    vocab_size = len(tokenizer.word_index)+1

    tag_size = len(tag2idx)+1

    print("Vocabulary :", vocab_size)

    print("Tags :", tag_size)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

        # ======================================================
    # Build Model
    # ======================================================

    model = Sequential()

    # Embedding Layer

    model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=64,
            input_length=MAX_LEN
        )
    )

    # Simple RNN Layer

    model.add(
        SimpleRNN(
            128,
            activation="tanh",
            return_sequences=True,
            dropout=0.3,
            recurrent_dropout=0.3
        )
    )

    # Hidden Layer

    model.add(
        TimeDistributed(
            Dense(
                64,
                activation="relu"
            )
        )
    )

    # Output Layer

    model.add(
        TimeDistributed(
            Dense(
                tag_size,
                activation="softmax"
            )
        )
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # ======================================================
    # Train Model
    # ======================================================

    history = model.fit(
        X_train,
        y_train,
        epochs=15,
        batch_size=32,
        validation_split=0.2
    )

    # ======================================================
    # Save Model
    # ======================================================

    model.save(MODEL)

    # ======================================================
    # Evaluate
    # ======================================================

    loss, accuracy = model.evaluate(
        X_test,
        y_test
    )

    print("\nAccuracy :", accuracy)

    print("Training Completed Successfully!")


    # ======================================================
# Prediction
# ======================================================

def predict_sentence(sentence):

    model = load_model(MODEL)

    with open(TOKENIZER, "rb") as f:
        tokenizer = pickle.load(f)

    with open(TAG_ENCODER, "rb") as f:
        idx2tag = pickle.load(f)

    words = sentence.lower().split()

    sequence = tokenizer.texts_to_sequences([words])

    sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post"
    )

    prediction = model.predict(
        sequence,
        verbose=0
    )

    prediction = np.argmax(
        prediction,
        axis=-1
    )[0]

    result = []

    for word, tag in zip(words, prediction):

        if tag == 0:
            continue

        result.append(
            (
                word,
                idx2tag.get(tag, "O")
            )
        )

    return result


# ======================================================
# Train Model Automatically
# ======================================================

if not os.path.exists(MODEL):
    train_model()


# ======================================================
# Streamlit UI
# ======================================================

st.set_page_config(
    page_title="Named Entity Recognition",
    page_icon="🧠",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

.title {
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#1f4e79;
}

.subtitle{
    text-align:center;
    color:#555555;
    font-size:18px;
    margin-bottom:20px;
}

.stButton>button{
    width:100%;
    background-color:#1f77b4;
    color:white;
    border-radius:10px;
    height:3em;
    font-size:18px;
    font-weight:bold;
}

.stTextArea textarea{
    border-radius:10px;
}

.result-box{
    background:#eef7ff;
    padding:15px;
    border-radius:10px;
    border:1px solid #cce5ff;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:25px;
    font-size:14px;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    "<div class='title'>🧠 Named Entity Recognition</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Many-to-Many RNN using SimpleRNN</div>",
    unsafe_allow_html=True
)

st.info(
    "💡 Enter an English sentence and the model will predict the entity tag for every word."
)

sentence = st.text_area(
    "✍ Enter Sentence",
    placeholder="Example: John lives in Hyderabad"
)

if st.button("🚀 Predict Tags"):

    if sentence.strip() == "":
        st.warning("Please enter a sentence.")

    else:

        output = predict_sentence(sentence)

        st.success("Prediction Completed Successfully!")

        result_df = pd.DataFrame(
            output,
            columns=["Word", "Predicted Tag"]
        )

        st.markdown(
            "<div class='result-box'>",
            unsafe_allow_html=True
        )

        st.dataframe(
            result_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown(
            "</div>",
            unsafe_allow_html=True
        )

st.markdown("---")

st.markdown(
"""
<div class='footer'>
Built using ❤️ TensorFlow | Keras | SimpleRNN | Streamlit
</div>
""",
unsafe_allow_html=True
)