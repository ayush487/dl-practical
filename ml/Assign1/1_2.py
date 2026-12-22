# Qeustion 1.2 : Multi-Layer Neural Network (MLNN) for Regression on Noisy Data
import numpy as np
import matplotlib.pyplot as plt

def g(x):
    return ((x - 2) * (2 * x + 1)) / (1 + x**2)

# 1. Same 15 noisy training points as 2.1
np.random.seed(42)
x_train = np.sort(np.random.uniform(-6, 12, 15))
y_true_train = g(x_train)
noise_rng = np.random.default_rng(101)
y_train = y_true_train + noise_rng.normal(0.0, np.sqrt(0.25), size=x_train.shape)

x_mean, x_std = np.mean(x_train), np.std(x_train)
x_norm = (x_train - x_mean) / x_std

# 2. Test points in [-6, 12] excluding exact 15 sample points
x_all = np.linspace(-6, 12, 500)
mask = ~np.any(np.isclose(x_all[:, None], x_train[None, :], atol=1e-2), axis=1)
x_test = x_all[mask]
y_true_test = g(x_test)
x_test_norm = (x_test - x_mean) / x_std

def train_mlnn(x, y, hidden_units, lr, seed=2026, max_epochs=15000, tol=1e-6):
    rng = np.random.default_rng(seed)
    n = len(x)
    X = x.reshape(-1, 1)

    W1 = rng.uniform(-0.2, 0.2, size=(1, hidden_units))
    b1 = rng.uniform(-0.2, 0.2, size=(1, hidden_units))
    W2 = rng.uniform(-0.2, 0.2, size=(hidden_units, 1))
    b2 = rng.uniform(-0.2, 0.2, size=(1, 1))

    prev_sse = np.inf
    for epoch in range(1, max_epochs + 1):
        z1 = X @ W1 + b1
        a1 = np.tanh(z1)
        y_hat = (a1 @ W2 + b2).reshape(-1)

        err = y - y_hat
        sse = float(np.sum(err ** 2))

        d_y_hat = -(err / n).reshape(-1, 1)
        dW2 = a1.T @ d_y_hat
        db2 = np.sum(d_y_hat, axis=0, keepdims=True)

        da1 = d_y_hat @ W2.T
        dz1 = da1 * (1.0 - a1 ** 2)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        delta = abs(prev_sse - sse)
        if epoch > 100 and delta < tol:
            break
        prev_sse = sse

    return (W1, b1, W2, b2)

configs = [(3, 0.05), (3, 0.01), (12, 0.05), (12, 0.01)]
models = {}

plt.figure(figsize=(10, 6))
for h, lr in configs:
    params, hist = train_mlnn(x_norm, y_train, h, lr)
    models[(h, lr)] = params
    plt.plot(hist, label=f"H={h}, lr={lr} (Final SSE={hist[-1]:.2f})")
    print(f"H={h:2d}, lr={lr:.2f} -> Epochs={len(hist):5d}, Final Noisy SSE={hist[-1]:.4f}")

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Training SSE (log scale)")
plt.title("2.1 MLNN Training Convergence")
plt.legend()
plt.grid(True)
plt.show()

def predict_mlnn(params, x_norm_vals):
    W1, b1, W2, b2 = params
    a1 = np.tanh(x_norm_vals.reshape(-1, 1) @ W1 + b1)
    return (a1 @ W2 + b2).reshape(-1)

configs = [(3, 0.05), (3, 0.01), (12, 0.05), (12, 0.01)]
preds = {}
sses = []
labels = []

for h, lr in configs:
    params = train_mlnn(x_norm, y_train, h, lr)
    y_pred = predict_mlnn(params, x_test_norm)
    preds[(h, lr)] = y_pred

    sse = float(np.sum((y_true_test - y_pred) ** 2))
    mse = float(np.mean((y_true_test - y_pred) ** 2))
    max_err = float(np.max(np.abs(y_true_test - y_pred)))
    sses.append(sse)
    labels.append(f'H={h}, lr={lr}')
    print(f'H={h:2d}, lr={lr:.2f} -> Test SSE={sse:8.4f}, MSE={mse:.4f}, Max|Err|={max_err:.4f}')

# Plot 1: Predicted vs True g(x)
plt.figure(figsize=(10, 6))
plt.plot(x_test, y_true_test, 'k-', linewidth=2.5, label='True g(x)')
plt.scatter(x_train, y_train, color='red', zorder=5, label='Noisy Train Points (15)')
for h, lr in configs:
    plt.plot(x_test, preds[(h, lr)], '--', label=f'MLNN H={h}, lr={lr}')
plt.ylim(-4, 5)
plt.xlabel('x')
plt.ylabel('g(x)')
plt.title('2.2 MLNN Predictions on Test Points')
plt.legend()
plt.grid(True)
plt.show()

# Plot 2: Bar chart of Test SSE
plt.figure(figsize=(8, 4.5))
plt.bar(labels, sses, color=['#2b6cb0', '#63b3ed', '#2f855a', '#68d391'])
plt.ylabel('Test SSE vs True g(x)')
plt.title('2.2 Test SSE Comparison Across MLNN Configs')
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.show()