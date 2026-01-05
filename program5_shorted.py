from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

base = DecisionTreeClassifier(random_state=42)

bag = BaggingClassifier(estimator=base, n_estimators=10, max_samples=0.8, bootstrap=True, random_state=42)

bag.fit(X_train, y_train)
y_pred = bag.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Number of Trees:", bag.n_estimators)
print("Base Learner:", base)
print("\nSample Tree:\n", export_text(bag.estimators_[0], feature_names=load_iris().feature_names))