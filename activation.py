import numpy as np

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(output):
    return output * (1 - output)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(output):
    return 1 - output**2

def get_activation_derivative(output, activation):
    if activation == "sigmoid":
        return sigmoid_derivative(output)

    elif activation == "tanh":
        return tanh_derivative(output)

    else:
        raise ValueError(
            "Activation must be sigmoid or tanh"
        )