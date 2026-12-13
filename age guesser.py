import pandas as pd
from sklearn.metrics import accuracy_score,classification_report
from sklearn.model_selection import train_test_split
df=pd.read_csv("/storage/emulated/0/Download/height_weight_age_dataset.csv")
#print(df.head)
#define x and y
X=df[[
           "height_cm",
           "weight_kg"]].values
y=df["age"].values
X_train,X_test,y_train,y_test=train_test_split(
X,y,
test_size=0.2,
random_state=42)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
pipe=Pipeline([("scale",StandardScaler()),
                             ("model",LinearRegression())
                             
                             ]) 
pipe.fit(X_train,y_train) 
           
user=float(input(" Enter your height:"))
weight_input=float(input("Enter your weight:"))
predictions=pipe.predict([[user,weight_input]])
print (f" Your age is ",predictions)