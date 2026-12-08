import numpy as np
from neural_network import predict

def evaluate(X, Y, weights, biases, activation="sigmoid", use_bias=True):
    predicted = predict(X, weights, biases, activation, use_bias)
    actual = np.argmax(Y, axis=1)
    accuracy = float(np.mean(predicted == actual) * 100)
    matrix = np.zeros((Y.shape[1], Y.shape[1]), dtype=int)
    for true_id, predicted_id in zip(actual, predicted):
        matrix[true_id, predicted_id] += 1
    return accuracy, matrix, predicted
