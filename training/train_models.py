import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
import joblib
import json

# print(os.getcwd())
def load_images(folder, label):
    images = []
    labels = []

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.resize(img, (64, 64))
        img = img.flatten()

        images.append(img)
        labels.append(label)
    
    return images, labels

cat_images, cat_labels = load_images("../datasets/cats",0)
dog_images, dog_labels = load_images("../datasets/dogs",1)

X = np.array(cat_images + dog_images)
y = np.array(cat_labels + dog_labels)


print("Total samples:", X.shape[0])
print("Feature size:", X.shape[1])
print("Labels count:", np.bincount(y))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train size:",X_train.shape[0])
print("Test size:",X_test.shape[0])

# ===================== SUPPORT VECTOR MACHINE =====================

svm = SVC(
    kernel="rbf",      # RBF = Radial Basis Function (non-linear kernel)
                       # Allows model to create curved decision boundaries
                       # Much better for image data than linear kernel

    C=10,              # Regularization parameter
                       # Higher C → tries to classify all training points correctly
                       # Lower C → allows more misclassification but generalizes better

    gamma="scale"      # Controls influence of a single training example
                       # 'scale' = 1 / (n_features * variance)
                       # Prevents overfitting and underfitting
)

svm.fit(X_train, y_train)
joblib.dump(svm, "../models/svm.pkl")

print("SVM trained")


# ===================== RANDOM FOREST =====================

rf = RandomForestClassifier(
    n_estimators=200,  # Number of decision trees in the forest
                       # More trees → better performance (up to a point)

    max_depth=20,      # Maximum depth of each tree
                       # Prevents trees from becoming too complex (overfitting)

    min_samples_split=5, # Minimum samples required to split a node
                          # Larger value → smoother, more general trees

    random_state=42    # Ensures reproducibility of results
)

rf.fit(X_train, y_train)
joblib.dump(rf, "../models/rf.pkl")

print("RF trained")


# ===================== LOGISTIC REGRESSION =====================

lr = LogisticRegression(
    max_iter=2000,     # Maximum number of iterations for convergence
                       # Higher value ensures convergence for large feature sets

    C=1.0,             # Inverse of regularization strength
                       # Smaller value → stronger regularization

    solver="lbfgs",    # Optimization algorithm
                       # 'lbfgs' works well for multiclass & large datasets
)

lr.fit(X_train, y_train)
joblib.dump(lr, "../models/lr.pkl")

print("LR trained")

# ===================== K MEANS =====================

kmeans = KMeans(n_clusters=2,random_state=42)
kmeans.fit(X_train)
joblib.dump(kmeans,"../models/kmeans.pkl")

print("K-Means trained")

y_pred = kmeans.predict(X_test)

acc1 = accuracy_score(y_test, y_pred)
acc2 = accuracy_score(y_test, 1 - y_pred)
kmeans_accuracy = max(acc1, acc2)

accuracies = {
    "svm": svm.score(X_test, y_test),
    "rf": rf.score(X_test, y_test),
    "lr": lr.score(X_test, y_test),
    "kmeans": kmeans_accuracy
}
with open("../models/accuracies.json", "w") as f:
    json.dump(accuracies,f)


print("SVM Accuracy:",accuracies["svm"])
print("RF Accuracy:",accuracies["rf"])
print("LR Accuracy:",accuracies["lr"])
print("K-Means Accuracy:",accuracies["kmeans"])