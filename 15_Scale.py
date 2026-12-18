import pandas as pd
from sklearn import linear_model
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data.csv")
print(df)

scale = StandardScaler()

X = df[["Weight", "Volume"]]
y = df["CO2"]

# Scaled X data.
scaledX = scale.fit_transform(X) # fit: υπολογίζει τα μ και σ για κάθε στήλη Weight/Volume.
                                 # transform: εφαρμόζει τον τύπο z = (x-μ)/σ.

regr = linear_model.LinearRegression()
regr.fit(scaledX, y) # Κάνω fit στα νέα scaled δεδομένα.

scaled = scale.transform([[2300, 1.3]]) # transform: εφαρμόζει απλώς τον τύπο z = (x-μ)/σ.
predictedCO2 = regr.predict([scaled[0]])
print(predictedCO2)
