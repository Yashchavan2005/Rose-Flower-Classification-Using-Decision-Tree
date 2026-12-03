############################################################
# Project Name : Rose Flower Classification Using Decision Tree
# Description  : Predict Rose Flower Freshness Status
#                using Decision Tree Classifier.
# Author       : Yash Kumar Chavan
# Date         : 03/12/2026
############################################################


# Import Required Libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score, classification_report


Border = "-" * 50


############################################################
# Step 01 : Load The Dataset
############################################################

print(Border)
print("Step 01 : Load The Dataset")
print(Border)

DataPath = "rose_flower_sample_dataset.csv"

df = pd.read_csv(DataPath)

print("Dataset Loaded Successfully")

print("\nFirst Five Entries:")
print(df.head())

print("\nLast Five Entries:")
print(df.tail())


############################################################
# Step 02 : Exploratory Data Analysis (EDA)
############################################################

print("\n" + Border)
print("Step 02 : Exploratory Data Analysis (EDA)")
print(Border)

print("\nShape Of Dataset:")
print(df.shape)

print("\nColumn Names:")
print(list(df.columns))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFreshness Status Distribution:")
print(df["Freshness_Status"].value_counts())

print("\nStatistical Report:")
print(df.describe())

print("\nData Analysis Completed Successfully")


############################################################
# Step 03 : Separate Independent And Dependent Variables
############################################################

print("\n" + Border)
print("Step 03 : Separate Independent And Dependent Variables")
print(Border)

# X : Independent Variables / Features
# Y : Dependent Variable / Target

X = df.drop(["Rose_ID", "Freshness_Status"], axis=1)

Y = df["Freshness_Status"]

print("\nIndependent Variables Shape:", X.shape)
print("Dependent Variable Shape:", Y.shape)


############################################################
# Step 04 : Data Visualization
############################################################

print("\n" + Border)
print("Step 04 : Data Visualization")
print(Border)

plt.figure(figsize=(8, 5))

for Variety in df["Rose_Variety"].unique():

    Temp = df[df["Rose_Variety"] == Variety]

    plt.scatter(
        Temp["Petal_Length_cm"],
        Temp["Petal_Width_cm"],
        label=Variety
    )

plt.title("Rose Flower Dataset - Scatter Plot")

plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")

plt.legend()
plt.grid()

plt.show()


############################################################
# Step 05 : Encode Categorical Columns
############################################################

print("\n" + Border)
print("Step 05 : Encode Categorical Columns")
print(Border)

Cat_Cols = X.select_dtypes(include=["object"]).columns

Encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1
)


############################################################
# Step 06 : Split Dataset Into Training And Testing
############################################################

print("\n" + Border)
print("Step 06 : Split Dataset Into Training And Testing")
print(Border)

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

# Fit Encoder On Training Data

X_train = X_train.copy()
X_test = X_test.copy()

X_train[Cat_Cols] = Encoder.fit_transform(X_train[Cat_Cols])

X_test[Cat_Cols] = Encoder.transform(X_test[Cat_Cols])

print("\nDataset Splitting Completed Successfully")

print("\nX Shape:", X.shape)
print("Y Shape:", Y.shape)

print("\nX Train:", X_train.shape)
print("X Test:", X_test.shape)

print("Y Train:", Y_train.shape)
print("Y Test:", Y_test.shape)


############################################################
# Step 07 : Build The Machine Learning Model
############################################################

print("\n" + Border)
print("Step 07 : Build The Model")
print(Border)

Model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

print("Decision Tree Model Created Successfully")


############################################################
# Step 08 : Train The Model
############################################################

print("\n" + Border)
print("Step 08 : Train The Model")
print(Border)

Model.fit(X_train, Y_train)

print("Model Trained Successfully")


############################################################
# Step 09 : Test The Model
############################################################

print("\n" + Border)
print("Step 09 : Test The Model")
print(Border)

Y_pred = Model.predict(X_test)

print("\nModel Testing Completed Successfully")

print("\nExpected Answers:")
print(Y_test.values)

print("\nPredicted Answers:")
print(Y_pred)


############################################################
# Step 10 : Evaluate The Model
############################################################

print("\n" + Border)
print("Step 10 : Model Evaluation")
print(Border)

Accuracy = accuracy_score(Y_test, Y_pred)

print("\nModel Accuracy:", Accuracy * 100, "%")

print("\nClassification Report:")

print(classification_report(Y_test, Y_pred))

print("\nProject Execution Completed Successfully")


############################################################
# End Of Project
############################################################