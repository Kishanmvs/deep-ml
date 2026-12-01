import numpy as np

def rref(matrix):
    A = np.array(matrix, dtype=float).copy()
    rows, cols = A.shape

    pivot_row = 0
    tol = 1e-10

    for col in range(cols):
        if pivot_row >= rows:
            break

        # Find the row with the largest absolute value in this column
        max_row = pivot_row + np.argmax(np.abs(A[pivot_row:, col]))

        # Skip the column if no valid pivot exists
        if abs(A[max_row, col]) < tol:
            continue

        # Swap rows
        A[[pivot_row, max_row]] = A[[max_row, pivot_row]]

        # Make the pivot equal to 1
        A[pivot_row] /= A[pivot_row, col]

        # Eliminate all other entries in the pivot column
        for r in range(rows):
            if r != pivot_row:
                A[r] -= A[r, col] * A[pivot_row]

        pivot_row += 1

    # Remove floating-point errors
    A[np.abs(A) < tol] = 0

    return A