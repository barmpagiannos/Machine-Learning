import pandas as pd
from sklearn import linear_model

# 1.
df = pd.read_csv("apartments.csv")
print(df)

# 2.
X = df[["Area_sqm", "Age_years"]]
y = df["Rent"]

regr = linear_model.LinearRegression()
regr.fit(X, y)

# 3.
sqm = 85
years = 10
predictRent = regr.predict([[sqm, years]])

print()
print(f"Πρόβλεψη ενοικίου για σπίτι {years} ετών και {sqm} τ.μ.: {predictRent[0]:.2f} ευρώ.\n")

# 4.
print(f"Συντελεστές παλινδρόμησης: {regr.coef_[0]:.3f}, {regr.coef_[1]:.3f}.")
print(f"Αυτό σημαίνει ότι για κάθε μία αύξηση στα τ.μ. (κρατώντας την άλλη μεταβλητή σταθερή),\nη τιμή του ενοικίου αυξάνεται κατά {regr.coef_[0]:.2f} ευρώ.")
print(f"Και ότι για κάθε μία αύξηση στα έτη (κρατώντας την άλλη μεταβλητή σταθερή),\nη τιμή του ενοικίου μεώνεται κατά {abs(regr.coef_[1]):.2f} ευρώ.\n")
