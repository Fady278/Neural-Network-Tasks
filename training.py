import numpy as np
from neural_network import initialize_parameters, forward_propagation, backpropagation, update_parameters

def train(X_train, Y_train, hidden_layers=None, learning_rate=0.01, epochs=1000,
          activation="sigmoid", use_bias=True, seed=None):
    if hidden_layers is None:
        hidden_layers = [4]
    if not hidden_layers or any(int(n) <= 0 for n in hidden_layers):
        raise ValueError("Hidden layers must contain positive neuron counts.")
    if learning_rate <= 0 or epochs <= 0:
        raise ValueError("Learning rate and epochs must be positive.")
    if activation not in ("sigmoid", "tanh"):
        raise ValueError("Activation must be sigmoid or tanh.")
    if seed is not None:
        np.random.seed(seed)

    weights, biases = initialize_parameters(X_train.shape[1], hidden_layers, Y_train.shape[1])
    Y_encoded = 2 * Y_train - 1 if activation == "tanh" else Y_train.copy()
    loss_history, accuracy_history = [], []

    for epoch in range(epochs):
        total_loss, correct = 0.0, 0
        for idx in np.random.permutation(len(X_train)):
            X, target = X_train[idx:idx+1], Y_encoded[idx:idx+1]
            acts = forward_propagation(X, weights, biases, activation, use_bias)
            output = acts[-1]
            total_loss += 0.5 * np.sum((output - target) ** 2)
            correct += int(np.argmax(output) == np.argmax(target))
            dW, db = backpropagation(target, acts, weights, activation)
            weights, biases = update_parameters(weights, biases, dW, db, learning_rate, use_bias)
        loss_history.append(total_loss / len(X_train))
        accuracy_history.append(100 * correct / len(X_train))
    return weights, biases, loss_history, accuracy_history
