import pandas as pd
import matplotlib.pyplot as plt
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier

# 1.
df = pd.read_csv("suppliers.csv")
print(df)

# 2.
d = {"GR": 0, "DE": 1, "CN": 2}
df["Origin"] = df["Origin"].map(d)
d = {"YES": 1, "NO": 0}
df["Approve"] = df["Approve"].map(d)

# 3.
X = df[["Price_EUR", "Delivery_Days", "Quality_Score", "Origin"]]
y = df["Approve"]

dtree = DecisionTreeClassifier()
dtree = dtree.fit(X, y)

tree.plot_tree(dtree, feature_names=features)
plt.show()

print()
print(dtree.predict([[170, 3, 8, 1]]))
print("[1] means 'GO'")
print("[0] means 'NO'")
