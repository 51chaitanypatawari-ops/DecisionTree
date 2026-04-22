# Decision Tree for Autonomous Cleaning Robot Actions

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# ---------------- DATASET ----------------
# Features:
# Battery_Level (%), Dirt_Level (1-10), Obstacle (0/1), Time_Available (minutes)
# Target:
# Action (0=Clean, 1=Avoid, 2=Recharge, 3=Wait)

data = {
    'Battery_Level': [80, 30, 20, 90, 50, 25, 60, 15, 40, 70],
    'Dirt_Level': [8, 5, 7, 2, 6, 9, 3, 8, 4, 7],
    'Obstacle': [0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
    'Time_Available': [30, 20, 10, 40, 25, 15, 35, 5, 20, 30],
    'Action': [0, 1, 2, 3, 0, 1, 3, 2, 0, 0]
}

df = pd.DataFrame(data)

# ---------------- PREPROCESSING ----------------
X = df[['Battery_Level', 'Dirt_Level', 'Obstacle', 'Time_Available']]
y = df['Action']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- MODEL TRAINING ----------------
model = DecisionTreeClassifier(criterion='gini', max_depth=4)
model.fit(X_train, y_train)

# ---------------- PREDICTION ----------------
y_pred = model.predict(X_test)

# ---------------- EVALUATION ----------------
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Predicted Actions:", list(y_pred))
print("Actual Actions:", list(y_test))

print("\nAccuracy:", accuracy)
print("Confusion Matrix:\n", cm)

# ---------------- VISUALIZE TREE ----------------
plt.figure(figsize=(12, 8))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Clean", "Avoid", "Recharge", "Wait"],
    filled=True
)
plt.title("Decision Tree for Robot Actions")
plt.show()

# ---------------- USER INPUT ----------------
print("\n--- Robot Decision System ---")
battery = float(input("Enter Battery Level (%): "))
dirt = float(input("Enter Dirt Level (1-10): "))
obstacle = int(input("Obstacle Present? (1=Yes, 0=No): "))
time = float(input("Enter Time Available (minutes): "))

new_data = [[battery, dirt, obstacle, time]]
result = model.predict(new_data)[0]

actions = ["CLEAN", "AVOID", "RECHARGE", "WAIT"]
print("Recommended Action:", actions[result])