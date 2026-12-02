# Week 07 - Deep Learning Lab

## Programs Included

1. **Reuters News Topic Classification** (`1BM25CD404_NAVANEETH_LAB7.ipynb`)
2. **IMDB Movie Review Sentiment Analysis** (`1BM25CD404_NAVANEETH_SENTIMENT_LAB-7.ipynb`)

---

## Program 1: Multi-Class Text Classification (Reuters Dataset)

### Aim

To classify Reuters newswire articles into 46 topic categories using an Embedding layer and a Bidirectional LSTM network.

### Dataset Used

- **Reuters Newswire Dataset** (`tensorflow.keras.datasets.reuters`)
- Vocabulary size (`num_words`): 10,000
- Maximum sequence length (`maxlen`): 200
- Number of classes: 46
- Training samples: 8,982 (with 20% validation split during training)

### Network Architecture

- Input layer: `(200,)`
- Embedding layer: `Embedding(10000, 128)`
- Bidirectional LSTM: 64 units (`return_sequences=False`)
- Dropout: `0.5`
- Output layer: `Dense(46, activation='softmax')`
- Optimizer: Adam | Loss: `sparse_categorical_crossentropy` | Epochs: 10 | Batch size: 64

---

## Program 2: Binary Sentiment Analysis (IMDB Dataset)

### Aim

To classify IMDB movie reviews as Positive or Negative using a Bidirectional LSTM model.

### Dataset Used

- **IMDB Movie Reviews Dataset** (`tensorflow.keras.datasets.imdb`)
- Vocabulary size (`num_words`): 10,000
- Maximum sequence length (`maxlen`): 200
- Split: 20,000 training, 5,000 validation, 25,000 test samples

### Network Architecture

- Input layer: `(200,)`
- Embedding layer: `Embedding(10000, 128)`
- Bidirectional LSTM: 64 units (`return_sequences=False`)
- Dropout: `0.5`
- Output layer: `Dense(1, activation='sigmoid')`
- Optimizer: Adam | Loss: `binary_crossentropy` | Epochs: 5 | Batch size: 64

### Additional Functionality

- Plots training and validation loss/accuracy curves.
- Evaluates accuracy on the test set.
- Includes `predict_sentiment(review)` to classify custom text reviews as `Positive` or `Negative`.

## Libraries Used

- NumPy
- TensorFlow / Keras
- Scikit-learn (`train_test_split`)
- Matplotlib
