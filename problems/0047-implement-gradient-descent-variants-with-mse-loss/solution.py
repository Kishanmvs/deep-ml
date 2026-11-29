import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    m = X.shape[0]

    for epoch in range(n_epochs):

        if method == 'batch':
            gradient = (2 / m) * X.T @ (X @ weights - y)
            weights = weights - learning_rate * gradient

        elif method == 'stochastic':
            for i in range(m):
                X_b = X[i:i+1]
                y_b = y[i:i+1]

                gradient = 2 * X_b.T @ (X_b @ weights - y_b)
                weights = weights - learning_rate * gradient

        elif method == 'mini_batch':
            for i in range(0, m, batch_size):
                X_b = X[i:i+batch_size]
                y_b = y[i:i+batch_size]
                k = len(X_b)

                gradient = (2 / k) * X_b.T @ (X_b @ weights - y_b)
                weights = weights - learning_rate * gradient

        else:
            raise ValueError("Invalid method")

    return weights