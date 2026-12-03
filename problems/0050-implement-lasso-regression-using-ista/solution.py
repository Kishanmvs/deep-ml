import numpy as np

def soft_threshold(w: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(w) * np.maximum(np.abs(w) - threshold, 0)


def l1_regularization_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4
) -> tuple:

    n_samples, n_features = X.shape

    weights = np.zeros(n_features)
    bias = 0.0

    for _ in range(max_iter):

        # 1. Calculate predictions
        y_pred = X @ weights + bias

        # 2. Calculate error
        error = y_pred - y

        # 3. Calculate MSE gradients
        dw = (X.T @ error) / n_samples
        db = np.mean(error)

        # 4. Gradient descent step
        temp_weights = weights - learning_rate * dw
        new_bias = bias - learning_rate * db

        # 5. Proximal step: L1 regularization
        new_weights = soft_threshold(
            temp_weights,
            learning_rate * alpha
        )

        # 6. Check convergence
        change = np.linalg.norm(new_weights - weights)

        weights = new_weights
        bias = new_bias

        if change < tol:
            break

    return weights, float(bias)