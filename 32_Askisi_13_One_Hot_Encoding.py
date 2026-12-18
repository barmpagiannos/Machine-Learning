import pandas as pd
from sklearn import linear_model

# 1.
machines = pd.read_csv("machines2.csv")

# 2.
ohe_machine_type = pd.get_dummies(machines["Machine_Type"])
print(ohe_machine_type)

# 3.
X = pd.concat([machines[["Batch_Size", "Temp_C"]], ohe_machine_type], axis=1)
y = machines["Energy_kWh"]

regr = linear_model.LinearRegression()
regr.fit(X,y)

# 4.
predictedkWh = regr.predict([[170, 52, 0,1,0,0]])
print()
print(f"Η πρόβλεψη κατανάλωσης ενέργειας (σε kWh) για μια νέα παρτίδα 170 τεμαχίων\nσε μηχάνημα τύπου Laser με θερμοκρασία λειτουργίας 52∘C είναι: {predictedkWh[0]:.2f} kWh\n")
