from sklearn.datasets import load_iris, fetch_california_housing
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error
import matplotlib.pyplot as plt

def run(model, loader, metric):
    X, y = loader(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(Xtr, ytr)
    preds = model.predict(Xte)
    print(metric.__name__, ":", metric(yte, preds))
    plot_tree(model, filled=True, max_depth=3)
    plt.show()

run(DecisionTreeClassifier(max_depth=3), load_iris, accuracy_score)
run(DecisionTreeRegressor(max_depth=5), fetch_california_housing, mean_absolute_error)