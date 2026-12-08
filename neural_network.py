import numpy as np
from activation import sigmoid, tanh, get_activation_derivative

def initialize_parameters(input_size, hidden_layers, output_size):
    sizes = [input_size] + list(hidden_layers) + [output_size]
    weights, biases = [], []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        weights.append(np.random.uniform(-limit, limit, (fan_in, fan_out)))
        biases.append(np.zeros((1, fan_out)))
    return weights, biases

def forward_propagation(X, weights, biases, activation="sigmoid", use_bias=True):
    fn = sigmoid if activation == "sigmoid" else tanh
    acts = [np.asarray(X, dtype=float)]
    for W, b in zip(weights, biases):
        z = acts[-1] @ W
        if use_bias:
            z = z + b
        acts.append(fn(z))
    return acts

def backpropagation(Y, activations, weights, activation="sigmoid"):
    dW, db = [None] * len(weights), [None] * len(weights)
    output = activations[-1]
    delta = (output - Y) * get_activation_derivative(output, activation)
    for layer in reversed(range(len(weights))):
        dW[layer] = activations[layer].T @ delta
        db[layer] = np.sum(delta, axis=0, keepdims=True)
        if layer > 0:
            delta = (delta @ weights[layer].T) * get_activation_derivative(
                activations[layer], activation
            )
    return dW, db

def update_parameters(weights, biases, dW, db, learning_rate, use_bias=True):
    for i in range(len(weights)):
        weights[i] -= learning_rate * dW[i]
        if use_bias:
            biases[i] -= learning_rate * db[i]
    return weights, biases

def predict(X, weights, biases, activation="sigmoid", use_bias=True):
    return np.argmax(forward_propagation(X, weights, biases, activation, use_bias)[-1], axis=1)
