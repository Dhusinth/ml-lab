import numpy as np
from sklearn.naive_bayes import GaussianNB

np.random.seed(42)
# Generate synthetic data
A = np.random.randn(50, 2) + 2
B = np.random.randn(50, 2) + 6


X = np.vstack([A, B])
y = np.array([0]*50 + [1]*50)  # 0 = Class A, 1 = Class B

# Train Gaussian Naive Bayes
model = GaussianNB()
model.fit(X, y)

# Test point
x_test = np.array([[4, 4]])
p = model.predict_proba(x_test)[0]
pred = model.predict(x_test)[0]

print(f"P(A|x)={p[0]:.4f}, P(B|x)={p[1]:.4f}, Prediction={'A' if pred==0 else 'B'}")