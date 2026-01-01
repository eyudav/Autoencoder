# Autoencoder
Project Overview

This project implements a simple Autoencoder in Python using NumPy.

An autoencoder is a type of neural network that learns a compressed representation of data and can reconstruct the original input from this representation. This is useful for:

Dimensionality reduction

Feature extraction

Data compression

This implementation allows the user to input data row by row, normalizes it, trains an autoencoder, and outputs:

The original input

The reconstructed data

The compressed hidden layer representation

Features

User-friendly input prompt for entering data row by row

Normalization of input data for training stability

Fully implemented single-hidden-layer autoencoder with:

Sigmoid activation function

Backpropagation learning

Configurable:

Hidden layer size (half of input dimension)

Learning rate

Number of epochs

Displays training loss every 200 epochs

Outputs reconstructed and compressed data

How to Use

Clone or download this repository.

Open terminal or PyCharm, navigate to the project folder.

Run the Python script:

python autoencoder.py


Enter your data row by row, with numbers separated by spaces.

Press Enter on an empty line to finish input.

The script will output:

Original data

Reconstructed data

Compressed representation (hidden layer)

Example

Input:

Row: 1 2 3
Row: 4 5 6
Row:


Output:

Original X:
[[1. 2. 3.]
 [4. 5. 6.]]

Reconstructed X:
[[1.01 1.99 3.01]
 [3.99 5.01 5.99]]

Compressed representation (hidden layer):
[[0.62 0.41]
 [0.98 0.72]]


(Values will vary depending on random initialization.)

Implementation Details

Normalization: Scales input to [0,1] for better convergence.

Activation Function: Sigmoid for hidden and output layers.

Backpropagation: Updates weights and biases with gradient descent.

Output Rescaling: Converts normalized output back to original scale.

Requirements

Python 3.x

NumPy

Install dependencies (if not installed):

pip install numpy

License

This project is for educational purposes. Feel free to modify and extend it for learning
