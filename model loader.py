import joblib

tf=joblib.load("/storage/emulated/0/ML project /tf.pkl")
user_choice=(input("Enter your message"))
new=tf.transform([user_choice])
#print(classification_report(y_test, predictions))
knn=joblib.load("/storage/emulated/0/ML project /spam_dector")
predictions =knn.predict(new)
print (f"I think it's ",predictions)


# Get student information
hours = float(input("Hours studied: "))
score = float(input("Previous score: "))
sleeping = float(input("Hours sleeping: "))

# Prepare input
new_student = [[hours, score, sleeping]]

# Load the scaler you saved
scaler = joblib.load("/storage/emulated/0/ML project /scaler")

new_student = scaler.transform(new_student)

# Predict

lr=joblib.load("/storage/emulated/0/ML project /done")
prediction = lr.predict(new_student)

if prediction[0] == 1:
    print("Student is predicted to PASS")
else:
    print("Student is predicted to FAIL")