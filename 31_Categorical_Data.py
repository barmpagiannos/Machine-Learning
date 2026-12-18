import pandas as pd
from sklearn import linear_model

# When your data has categories represented by strings, it will be difficult
# to use them to train machine learning models which often only accepts numeric data.

# Instead of ignoring the categorical data and excluding the information from our model,
# you can tranform the data so it can be used in your models.

# We already converted strings to numerical values in Decision Trees section.
# But in Multiple Regression section we excluded Car and Model string values.

cars = pd.read_csv("data.csv")

# The information about the car brand or the car model might help us make a
# better prediction of the CO2 emitted.

# ONE-HOT ENCODING
ohe_cars = pd.get_dummies(cars[["Car"]]) # Μετατρέπω σε one hot encoding μόνο τη στήλη Car.

X = pd.concat([cars[["Volume", "Weight"]], ohe_cars], axis=1)
y = cars["CO2"]

regr = linear_model.LinearRegression() # Create the linear regression object.
regr.fit(X,y) # fit the model in the data.

##predict the CO2 emission of a VW where the weight is 2300kg, and the volume is 1300cm3:
predictedCO2 = regr.predict([[2300, 1300,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0]])
print(f"The CO2 emission of a VW where the weight is 2300kg, and the volume is 1300cm3 is: {predictedCO2}")
