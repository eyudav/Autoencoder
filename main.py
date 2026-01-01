#              GROUP MEMBERS
#     NAME                            ID
# 1. EYU DAWIT                   UGR/4450/15
# 2. TADESSE AGEGNEW             UGR/0880/13
# 3. SHIBESHI MELESE             UGR/2980/15
# 4. HABTE SELASSIE FITSUM       UGR/7654/12

import numpy as np

# USER INPUT

print("Enter your data row by row, numbers separated by spaces.")
print("Enter an empty line when done.")

data = []
while True:
    line = input("Row: ")
    if line.strip() == "":
        break
    row = [float(x) for x in line.strip().split()]
    data.append(row)

X_original = np.array(data, dtype=float)


# NORMALIZATION

X_min = X_original.min(axis=0)
X_max = X_original.max(axis=0)


range_vals = X_max - X_min
range_vals[range_vals == 0] = 1


X = (X_original - X_min) / range_vals


# AUTOENCODER SETUP

n_samples, input_dim = X.shape
hidden_dim = max(1, input_dim // 2)

np.random.seed(42)
W1 = np.random.randn(input_dim, hidden_dim) * 0.1
b1 = np.zeros((1, hidden_dim))
W2 = np.random.randn(hidden_dim, input_dim) * 0.1
b2 = np.zeros((1, input_dim))

# ACTIVATION FUNCTIONS

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(a):
    return a * (1 - a)


# BACKPROPAGATION

learning_rate = 0.5
epochs = 1000

for epoch in range(epochs):

    h = sigmoid(np.dot(X, W1) + b1)
    X_hat = sigmoid(np.dot(h, W2) + b2)


    delta_out = (X - X_hat) * sigmoid_derivative(X_hat)
    delta_hidden = np.dot(delta_out, W2.T) * sigmoid_derivative(h)


    W2 += learning_rate * np.dot(h.T, delta_out) / n_samples
    b2 += learning_rate * np.mean(delta_out, axis=0, keepdims=True)
    W1 += learning_rate * np.dot(X.T, delta_hidden) / n_samples
    b1 += learning_rate * np.mean(delta_hidden, axis=0, keepdims=True)


    if epoch % 200 == 0:
        loss = np.mean((X - X_hat) ** 2)
        print(f"Epoch {epoch}, Loss: {loss:.6f}")


# RESCALE OUTPUT

X_reconstructed = X_hat * range_vals + X_min


print("\nOriginal X:")
print(X_original)

print("\nReconstructed X:")
print(X_reconstructed)

print("\nCompressed representation (hidden layer):")
print(h)

