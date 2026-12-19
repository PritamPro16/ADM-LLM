import numpy as np

print("===== ADM-LLM SYSTEM TEST =====")

np.random.seed(42)

a = np.random.randn(3, 3)
b = np.random.randn(3, 3)

result = np.matmul(a, b)

print("Matrix A:\n", a)
print("Matrix B:\n", b)
print("Matrix Multiplication:\n", result)

print("NumPy Version:", np.__version__)

print("SYSTEM TEST SUCCESSFUL")