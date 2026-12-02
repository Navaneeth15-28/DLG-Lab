# Week 06 - Deep Learning Lab

## Program Title

Music Sequence Generation and Audio Synthesis using Bidirectional LSTM

## Notebook

- `1BM25CD404_NAVANEETH_LAB_6.ipynb`

## Aim

To train a stacked Bidirectional LSTM network to generate musical note sequences, plot training/validation metrics, and synthesize audio previews of the generated notes.

## Dataset Used

Synthetic random note sequences generated using NumPy (`np.random.seed(42)`):

- Number of unique notes (`num_notes`): 50
- Sequence length: 30
- Number of sequences: 1,000
- Input (`x_train`): shape `(1000, 29, 50)` (one-hot encoded)
- Target (`y_train`): shape `(1000, 29, 50)` (one-hot encoded, shifted by one step)

## Libraries Used

- NumPy
- TensorFlow / Keras
- Matplotlib

## Network Architecture

- Input layer: `(29, 50)`
- Bidirectional LSTM: 128 units (`return_sequences=True`)
- Bidirectional LSTM: 128 units (`return_sequences=True`)
- Output layer: `TimeDistributed(Dense(50, activation='softmax'))`
- Optimizer: Adam (`learning_rate=0.001`)
- Loss function: Categorical Crossentropy
- Epochs: 20, Batch size: 64, Validation split: 0.2

## Procedure

1. Generate synthetic note sequences and one-hot encode input and target pairs.
2. Build and compile the stacked Bidirectional LSTM model.
3. Train the model for 20 epochs with a 20% validation split.
4. Plot training and validation loss and accuracy curves over epochs.
5. Generate 50 notes autoregressively using `generate_music()`.
6. Synthesize audio previews across multiple instrument timbres (Piano, Guitar, Violin, Flute, Omni Reverse) and save `generated_music_omni_reverse.wav`.

## Result

The model trained for 20 epochs, plotted the loss and accuracy curves, generated a 50-note sequence, and exported synthesized audio to `generated_music_omni_reverse.wav`.
