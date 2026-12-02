# Week 05 - Deep Learning Lab

## Program Title

Music Note Sequence Generation using Bidirectional LSTM

## Notebook

- `1BM25CD404_NAVANEETH_LAB5.ipynb`

## Aim

To build and train a Bidirectional LSTM sequence model using TensorFlow/Keras to predict and generate synthetic musical note sequences and visualize the generated notes as a piano roll.

## Dataset Used

Synthetic random note sequences generated using NumPy (`np.random.seed(7)`):

- Number of unique notes (`num_notes`): 40
- Sequence length: 25
- Number of sequences: 1,200
- Input (`x_train`): first 24 notes of each sequence, one-hot encoded to shape `(1200, 24, 40)`
- Target (`y_train`): shifted by one time step (next note), one-hot encoded to shape `(1200, 24, 40)`

## Libraries Used

- NumPy
- TensorFlow / Keras
- Matplotlib

## Network Architecture

- Input layer: `(24, 40)`
- Bidirectional LSTM: 100 units (`return_sequences=True`)
- Bidirectional LSTM: 100 units (`return_sequences=True`)
- Output layer: `TimeDistributed(Dense(40, activation='softmax'))`
- Optimizer: Adam (`learning_rate=0.001`)
- Loss function: Categorical Crossentropy
- Epochs: 15, Batch size: 64, Validation split: 0.2

## Procedure

1. Generate synthetic note sequences and create shifted input-target pairs.
2. One-hot encode the note sequences using `to_categorical`.
3. Define and compile the stacked Bidirectional LSTM model.
4. Train the model for 15 epochs with a 20% validation split.
5. Autoregressively generate 40 new notes from a random starting sequence using `generate_music()`.
6. Plot the generated sequence as a piano roll heatmap using Matplotlib.

## Result

The Bidirectional LSTM model was trained on the synthetic note sequences, generated a 40-note sequence, and visualized the note activations over time steps as a piano roll.
