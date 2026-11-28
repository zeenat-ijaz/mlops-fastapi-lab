import sys
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

d = load_iris()
m = RandomForestClassifier(n_estimators=50, random_state=42).fit(d.data, d.target)
joblib.dump({"model": m, "classes": list(d.target_names)}, "model.joblib")
print("saved, train acc", m.score(d.data, d.target))
