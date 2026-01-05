from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import BaggingClassifier

X, y = load_iris(return_X_y= True)
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size= 0.3, random_state=42)

base = DecisionTreeClassifier(random_state=42)
bag = BaggingClassifier(estimator= base, 
                        n_estimators=10,
                        max_samples=0.8,
                        bootstrap=True,
                        random_state=42)

bag.fit(x_train, y_train)
predict = bag.predict(x_test)

print(f"Accuracy: {accuracy_score(y_test, predict)}")
print(f"No.of.Trees: {bag.n_estimators}")
print(f"Base Learner: {base}")
print(f"Sample Tree : \n {export_text(bag.estimators_[0], feature_names=load_iris().feature_names)}")