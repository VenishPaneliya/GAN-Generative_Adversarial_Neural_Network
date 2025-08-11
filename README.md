# GAN - Generative Adversarial Neural Network 

This project implements a Generative Adversarial Network (GAN) using TensorFlow and Keras to generate images that resemble those in the Fashion MNIST dataset.
It consists of a Generator and a Discriminator that are trained together in an adversarial process.

## 📖 Table of Contents
- Features
- Project Structure
- Requirements
- Dataset
- Model Architecture
- Training Details
- How to Run
- Sample Outputs
- Notes
- License

## ✨ Features
- Loads and preprocesses Fashion MNIST dataset from tensorflow_datasets.
- Custom-built Generator and Discriminator models.
- Uses custom training loop via tf.keras.Model subclassing.
- Implements noise injection to stabilize GAN training.
- Saves generated images after each epoch.
- Supports saving and loading trained model weights.

## 📂 Project Structure
.
├── GAN-generative_adversarial_neural_network_.py   
├── README.md                                       

## ⚙️ Requirements
pip install tensorflow tensorflow-gpu matplotlib tensorflow-datasets ipywidgets

## 📦 Dataset
The project uses the Fashion MNIST dataset, which contains 70,000 grayscale images of fashion items across 10 categories.
Images are:
- Size: 28x28 pixels
- Color: Grayscale
- Classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

## 🧠 Model Architecture
### Generator
- Dense layer to expand input latent vector → reshape to (7, 7, 128)
- Upsampling followed by Conv2D + LeakyReLU blocks
- Final Conv2D with sigmoid activation for output image

### Discriminator
- Multiple Conv2D + LeakyReLU + Dropout blocks
- Flatten → Dense layer with sigmoid activation for binary classification (real/fake)

## 📊 Training Details
- Loss Functions:
- - Generator: Binary Crossentropy
- - Discriminator: Binary Crossentropy

- Optimizers:
- - Generator: Adam (lr = 0.0001)

- - Discriminator: Adam (lr = 0.00001)

- Batch Size: 128
- Epochs: 20 (configurable)
- Noise Injection: ±0.15 uniform noise to discriminator labels
