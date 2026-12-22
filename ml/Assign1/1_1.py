# Question 1.1: Polynomial Approximation of a Rational Function
import numpy as np
import matplotlib.pyplot as plt
# 1. Function define
def g(x):
    return ((x - 2) * (2 * x + 1)) / (1 + x**2)
x_true = np.linspace(-6, 12, 500)
y_true = g(x_true)
# 2. For True curve, dense points in [-6, 12]
plt.figure(figsize=(10, 5))
plt.plot(x_true, y_true, 'b-', linewidth=2, label='g(x) = (x-2)(2x+1)/(1+x^2)')
plt.xlabel('x')
plt.ylabel('y = g(x)')
plt.title('Rational Function g(x) on [-6, 12]')
plt.legend()
plt.grid(True)
plt.show()
# 3. Select 15 random points in [-6, 12] for training
np.random.seed(42)
x_sample = np.sort(np.random.uniform(-6, 12, 15))
y_sample = g(x_sample)
# 4. Alag-alag degrees ke polynomials fit karke plot karo
degrees = [ 3, 6, 14]

plt.figure(figsize=(10, 6))
plt.plot(x_true, y_true, 'k-', linewidth=2.5, label='True g(x)')
plt.scatter(x_sample, y_sample, color='red', zorder=5, label='15 Sample Points')

for deg in degrees:
    coeffs = np.polyfit(x_sample, y_sample, deg)   # Polynomial coefficients
    y_pred = np.polyval(coeffs, x_true)            # Predicted values on x_true
    plt.plot(x_true, y_pred, '--', label=f'Degree {deg}')

plt.ylim(-3, 4)  # High degree ke extreme spikes plot kharab na karein isliye limit
plt.xlabel('x')
plt.ylabel('g(x)')
plt.title('Polynomial Approximation of g(x) using 15 Points')
plt.legend()
plt.grid(True)
plt.show()
# Grid points excluding exact 15 sample points
x_all = np.linspace(-6, 12, 500)
mask = ~np.any(np.isclose(x_all[:, None], x_sample[None, :], atol=1e-2), axis=1)
x_test = x_all[mask]
y_true_test = g(x_test)

degrees_to_check = [3, 6, 14]

plt.figure(figsize=(10, 6))
for deg in degrees_to_check:
    coeffs = np.polyfit(x_sample, y_sample, deg)
    y_pred_test = np.polyval(coeffs, x_test)
    pointwise_error = y_true_test - y_pred_test

    print(f'Degree {deg:2d} -> Max |Error|: {np.max(np.abs(pointwise_error)):.4f}, ',
          f'Mean Error: {np.mean(pointwise_error):.4f}')

    plt.plot(x_test, pointwise_error, label=f'Degree {deg} Error')

plt.axhline(0, color='black', linewidth=0.8)
plt.ylim(-4, 4)
plt.xlabel('x')
plt.ylabel('Pointwise Error: g(x) - f(x)')
plt.title('(ii) Pointwise Error on Non-Sample Points in [-6, 12]')
plt.legend()
plt.grid(True)
plt.show()
degrees = list(range(1, 15))
sse_test = []
sse_train = []

for deg in degrees:
    coeffs = np.polyfit(x_sample, y_sample, deg)
    y_pred_test = np.polyval(coeffs, x_test)
    y_pred_train = np.polyval(coeffs, x_sample)

    sse_test.append(np.sum((y_true_test - y_pred_test) ** 2))
    sse_train.append(np.sum((y_sample - y_pred_train) ** 2))

plt.figure(figsize=(10, 5))
plt.plot(degrees, sse_test, 'ro-', linewidth=2, label='Test SSE (Non-sample points)')
plt.plot(degrees, sse_train, 'bs--', linewidth=1.5, label='Train SSE (15 sample points)')
plt.xticks(degrees)
plt.xlabel('Polynomial Degree')
plt.ylabel('Sum of Squared Errors (SSE)')
plt.title('(iii) SSE vs. Degree of Polynomial')
plt.legend()
plt.grid(True)
plt.show()