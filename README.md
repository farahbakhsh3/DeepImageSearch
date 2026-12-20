# DeepImageSearch

An experimental image-retrieval project built around CIFAR-10. The included TensorFlow/Keras pipeline trains a convolutional autoencoder with an auxiliary classifier, extracts latent image features, stores those features in a pickle index, and retrieves visually similar training images using Euclidean distance.

This repository contains a Google Colab-oriented notebook and a Python export of the experiment.

## Project files

- `ImageSearch4.ipynb` — primary Google Colab notebook.
- `imagesearch4.py` — Python export of the notebook workflow.
- `LICENSE` — GNU General Public License v3.0.

## Workflow

1. Loads CIFAR-10 through Keras and normalizes image values to `[0, 1]`.
2. Builds a convolutional autoencoder with an auxiliary classification output.
3. Trains using reconstruction loss and sparse categorical cross-entropy.
4. Saves the model and extracts latent representations for training images.
5. Serializes image indexes and feature vectors to a pickle file.
6. Encodes test images and ranks training examples by Euclidean distance in latent-feature space.
7. Displays query images and retrieval montages.

The source uses 32×32 RGB input images and CIFAR-10. Training and artifact paths are configured in the script.

## Environment

The experiment was authored for Google Colab and uses TensorFlow/Keras, NumPy, Matplotlib, imutils, scikit-image, OpenCV, and Google Colab integration.

The exported script imports `google.colab` modules and contains a notebook shell command (`!nvidia-smi`). It is not a drop-in standalone Python CLI. Prefer opening `ImageSearch4.ipynb` in Google Colab and running its cells in order.

No pinned dependency versions or requirements file are provided. Compatibility depends on the TensorFlow, Keras, NumPy, and OpenCV versions in the selected runtime.

## Data and generated artifacts

CIFAR-10 is downloaded through Keras. The experiment mounts Google Drive and writes model, checkpoint, plot, and feature-index artifacts under:

```text
/content/drive/My Drive/ImageSearch4/
```

Ensure this directory is writable. In a fresh runtime, complete training and feature-index generation before running the retrieval stage, which loads the saved model and pickle index.

## Retrieval implementation and limitations

The current `perform_search()` function computes Euclidean distance against every stored feature vector, sorts all candidates, and returns the nearest results. This is a brute-force linear scan, not a FAISS-backed index; a commented installation note does not indicate active FAISS integration.

The repository has no automated test suite, pinned environment, or separate command-line interface. Training is resource-intensive and may require a GPU-enabled runtime.

## License

GNU General Public License v3.0. See [LICENSE](LICENSE).
