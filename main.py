import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error

# -----------------------------------
# STEP 1 — Generate Random Samples
# -----------------------------------

np.random.seed(42)

samples = 1000

x1 = np.random.uniform(1.5, 10, samples)
x2 = np.random.uniform(2.5, 10, samples)

# -----------------------------------
# STEP 2 — Apply Constraints
# -----------------------------------

feasible_data = []

for i in range(samples):

    c1 = x1[i] * (x2[i]**2) >= 8
    c2 = x1[i] + 2*x2[i] >= 6
    c3 = x1[i] + x2[i] >= 4

    if c1 and c2 and c3:

        Z = 2*x1[i] + 2*x2[i]

        feasible_data.append([x1[i], x2[i], Z])

# Convert to DataFrame
df = pd.DataFrame(feasible_data, columns=['x1', 'x2', 'Z'])

print(df.head())

# -----------------------------------
# STEP 3 — Prepare ANN Data
# -----------------------------------

X = df[['x1', 'x2']]
y = df['Z']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------
# STEP 4 — Create ANN Model
# -----------------------------------

model = MLPRegressor(
    hidden_layer_sizes=(10, 10),
    activation='relu',
    solver='adam',
    max_iter=2000,
    random_state=42
)

# Train ANN
model.fit(X_train, y_train)

# -----------------------------------
# STEP 5 — Predictions
# -----------------------------------

y_pred = model.predict(X_test)

# -----------------------------------
# STEP 6 — Accuracy
# -----------------------------------

mse = mean_squared_error(y_test, y_pred)

print("\nMean Squared Error:", mse)

# -----------------------------------
# STEP 7 — Plot Results
# -----------------------------------

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Z")
plt.ylabel("Predicted Z")

plt.title("Actual vs Predicted Values")

plt.grid(True)

plt.show()
