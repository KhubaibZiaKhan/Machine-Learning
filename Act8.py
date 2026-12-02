import pandas as pd
import matplotlib.pyplot as plt

import math 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("insurance_data.csv")

print(df.head())

plt.scatter(df.age, df.bought_insurance, marker='+', color='red')
plt.xlabel("Age")
plt.ylabel("Bought Insurance")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    df[['age']],
    df.bought_insurance,
    train_size=0.8,
    random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

print("Model Acuracy:", model.score(X_test,y_test))

y_predicted = model.predict(X_test)

print("Prediction:", y_predicted)
print("Actual Values:", y_test.values)

print("Coefficient:",model.coef_)
print("Intercept:", model.intercept_)

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def prediction_function(age):

     z = model.coef_[0][0] * age + model.intercept_[0]

     probabilty = sigmoid(z)

     prediction = 1 if probabilty >= 0.5 else 0

     return probabilty, prediction

for age in [35, 43]:
     probabilty, prediction = prediction_function(age)

     print(f"/nAge: {age}")
     print(f"Probabilty: {probabilty:.4f}")
     print(f"Prediction: {prediction}")