import pandas as pd
from sklearn.tree import DecisionTreeClassifiere

# Dataset
data = [
    ["Sunny","Hot","High","Weak","Yes"],
    ["Sunny","Hot","High","Strong","Yes"],
    ["Overcast","Hot","High","Weak","Yes"],
    ["Rain","Mild","High","Weak","Yes"],
    ["Rain","Cool","Normal","Weak","Yes"],
    ["Rain","Cool","Normal","Strong","No"],
    ["Overcast","Cool","Normal","Strong","Yes"],
    ["Sunny","Mild","High","Weak","No"],
    ["Sunny","Cool","Normal","Weak","Yes"],
    ["Rain","Mild","Normal","Weak","Yes"],
    ["Sunny","Mild","Normal","Strong","Yes"],
    ["Overcast","Mild","High","Strong","Yes"],
    ["Overcast","Hot","Normal","Weak","Yes"],
    ["Rain","Mild","High","Strong","No"]
]

df = pd.DataFrame(data, columns=["Outlook","Temperature","Humidity","Wind","Play"])

# Convert categorical data to numbers
X = pd.get_dummies(df.iloc[:,:-1])
y = df["Play"]

# Decision Tree using entropy
model = DecisionTreeClassifier(criterion="entropy", random_state=0)
model.fit(X, y)

# Find best root attribute
importances = model.feature_importances_
features = X.columns

best_feature = features[importances.argmax()]

print("Best Root Attribute:", best_feature)