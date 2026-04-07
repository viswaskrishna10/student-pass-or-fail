import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# 1. Create Synthetic Data (Scores and Attendance)
np.random.seed(42)
num_students = 100
# Features: [Test Score (0-100), Attendance (0-100)]
scores = np.random.randint(40, 100, num_students)
attendance = np.random.randint(40, 100, num_students)
X = np.column_stack((scores, attendance))

# Target: 1 for Pass, 0 for Fail (Logic: Pass if score + attendance > 130)
y = (scores + attendance > 130).astype(int)

# 2. Split and Train the Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = LogisticRegression()
model.fit(X_train, y_train)

# 3. Visualization
plt.figure(figsize=(10, 6))

# Plot the data points
plt.scatter(X[y == 1, 0], X[y == 1, 1], color='green', label='Pass', edgecolors='k')
plt.scatter(X[y == 0, 0], X[y == 0, 1], color='red', label='Fail', edgecolors='k')

# Calculate the Decision Boundary line
b = model.intercept_[0]
w1, w2 = model.coef_.T
intercept = -b/w2
slope = -w1/w2
x_vals = np.array([40, 100])
y_vals = slope * x_vals + intercept

# Plot the line
plt.plot(x_vals, y_vals, "--", color="blue", label="Decision Boundary")

plt.xlabel('Test Score (%)')
plt.ylabel('Attendance (%)')
plt.title('Student Performance Analyzer: Pass/Fail Prediction')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()