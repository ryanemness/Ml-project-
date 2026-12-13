import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,classification_report
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
df=pd.read_csv("/storage/emulated/0/Download/sms_dataset.csv")
#print(df. head)
#print (df.columns)
#print (df.shape)
#define data

X=df["message"]
y=df["label"]

X_train,X_test,y_train,y_test=train_test_split(
X,y,
test_size=0.2,
random_state=42
)
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
tf=TfidfVectorizer()
X_train_numbers = tf.fit_transform(X_train)
X_test_numbers=tf.transform(X_test)
#joblib.dump(tf, "tf.pkl")
#print ("tf saved")
sv=SVC()
sv.fit(X_train_numbers,y_train)
#joblib.dump(lr,"spam_dector")
#print ("model saved")
predictions = sv.predict(X_test_numbers)
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))
user_choice=(input("Enter your message"))
new=tf.transform([user_choice])
predictions =sv.predict(new)
print (f"I think it's ",predictions )
