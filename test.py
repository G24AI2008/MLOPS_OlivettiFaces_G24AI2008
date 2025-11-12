from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

data = fetch_olivetti_faces()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = joblib.load('savedmodel.pth')
acc = model.score(X_test, y_test)
print(f"Test Accuracy: {acc * 100:.2f}%")
