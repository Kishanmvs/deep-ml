import numpy as np

def compute_qkv(X, W_q, W_k, W_v):
    """Compute Query, Key, Value matrices from input X and weight matrices."""
    Q = np.dot(X, W_q)
    K = np.dot(X, W_k)
    V = np.dot(X, W_v)
    return Q, K, V


def self_attention(Q, K, V):
    """
    Compute scaled dot-product self-attention.
    """
    d_k = K.shape[1]

    # Step 1: Calculate attention scores
    scores = np.dot(Q, K.T) / np.sqrt(d_k)

    # Step 2: Apply softmax row-wise (numerically stable)
    scores = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    attention_weights = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    # Step 3: Calculate attention output
    output = np.dot(attention_weights, V)

    return output