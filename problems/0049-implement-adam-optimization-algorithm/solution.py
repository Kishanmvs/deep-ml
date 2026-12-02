
import numpy as np

def adam_optimizer(f, grad, x0, learning_rate=0.001,
                   beta1=0.9, beta2=0.999,
                   epsilon=1e-8, num_iterations=10):

    x = np.array(x0, dtype=float)

    m = np.zeros_like(x)  # First moment
    v = np.zeros_like(x)  # Second moment

    for t in range(1, num_iterations + 1):

        g = grad(x)

        # Update moments
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g ** 2)

        # Bias correction
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)

        # Update parameters
        x -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)

    return x
