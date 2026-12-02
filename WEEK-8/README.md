# Week 08 - Deep Learning Lab

## Program Title

Denoising Autoencoder on MNIST Handwritten Digits

## Notebook

- `1BM25CD404_NAVANEETH_LAB_08.ipynb`

## Aim

To build and train a fully connected Denoising Autoencoder using Keras to reconstruct clean MNIST handwritten digit images from noisy inputs.

## Dataset Used

- **MNIST Dataset** (`tensorflow.keras.datasets.mnist`)
- Training images: 60,000 (flattened to 784 features, normalized to `[0, 1]`)
- Test images: 10,000 (flattened to 784 features, normalized to `[0, 1]`)
- Noise injection: Gaussian noise with `noise_factor = 0.2`, clipped to `[0, 1]`

## Libraries Used

- NumPy
- TensorFlow / Keras
- Matplotlib

## Network Architecture

- Input layer: `784`
- Encoder: `Dense(500, relu)` -> `Dense(300, relu)` -> `Dense(100, relu)` (bottleneck)
- Decoder: `Dense(300, relu)` -> `Dense(500, relu)` -> `Dense(784, sigmoid)`
- Optimizer: Adam
- Loss function: Mean Squared Error (`mean_squared_error`)
- Epochs: 2, Batch size: 200

## Procedure

1. Load and normalize the MNIST dataset, flattening `28x28` images into `784`-dimensional vectors.
2. Add Gaussian noise (`noise_factor = 0.2`) to both training and test sets and clip values to `[0, 1]`.
3. Construct and compile the symmetric Dense autoencoder with a 100-unit bottleneck.
4. Train the model to map noisy images (`x_train_noisy`) back to clean images (`X_train`).
5. Reconstruct test images from `x_test_noisy` and display a 3x10 comparison grid of Original, Noisy, and Reconstructed digits.

## Result

The denoising autoencoder learned to remove Gaussian noise from corrupted MNIST digits and reconstruct recognizable digit images.
