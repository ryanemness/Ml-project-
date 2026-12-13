import torch 
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from  sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
df =pd.read_csv("/storage/emulated/0/Download/student_ml_dataset.csv")
print(df.head())
print(df.columns)
X = df[
    [
        "hours_studied",
        "previous_score",
        "sleep_hours"
    ]
].values

y = df["passed"].values

y = df["passed"].values
X_train,X_test,y_train,y_test=train_test_split(
X,y,
test_size=0.2,
random_state=42)
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
from sklearn.linear_model import LogisticRegression
lr=LogisticRegression()
lr.fit(X_train,y_train)
print (lr.score(X_test,y_test))

hours =float(input(" enter hours of study"))
score=float(input(" previous score"))
sleeping=float(input(" Hours of sleeping 💤"))  
new_student = [[hours,score,sleeping]]
new_student=scaler.transform(new_student)     
predictions=lr.predict(new_student)  
print (f"this is it"  ,predictions)
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)
y_pred = lr.predict(X_test)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))