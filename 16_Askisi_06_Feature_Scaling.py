import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn import linear_model

scaler = StandardScaler() # Ο scaler των δεδομένων μου.

# 1.
df = pd.read_csv("machines.csv")
print(df)

# 2.
X = df[["RPM", "Pressure_bar"]]
y = df["Power_kW"]

scaledX = scaler.fit_transform(X) # Κανονικοποιώ το διάνυσμα X.
print(scaledX)

# 3.
regr = linear_model.LinearRegression()
regr.fit(scaledX, y)

# 4.
scaled = scaler.transform([[3200, 4.9]])
predictedkW = regr.predict(scaled)

print()
print(f"Η ισχύς για μια μηχανή 3200 RPM και 4.9 bar είναι {predictedkW[0]:.2f} kW (πρόβλεψη).\n")
