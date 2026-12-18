import pandas as pd
from sklearn import linear_model

# Multiple regression is like linear regression, but with more than one independent value,
# meaning that we try to predict a value based on two or more variables.

df = pd.read_csv("data.csv")

print(df)

X = df[["Weight", "Volume"]]
y = df[["CO2"]]

# Το y εξαρτάται ΓΡΑΜΜΙΚΑ από το Weight και ΓΡΑΜΜΙΚΑ από το Volume. Όχι πολυωνυμικά.

# Use LinearRegression() method to create a linear regression object.
regr = linear_model.LinearRegression() # Καλώ τη μέθοδο της κλάσης (;) linear_model.
regr.fit(X,y)

predictedCO2 = regr.predict([[2300, 1300]])
print()
print(f"Ένα αυτοκίνητο 2300 κιλών και 1300 κυβικών, παράγει {predictedCO2} CO2/km.")
print(f"Οι συντελεστές βάρους έναντι CO2 και κυβικών έναντι CO2 είναι: {regr.coef_}")
