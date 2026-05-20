# Student Outcome Prediction using ANN 🎓

This project uses an Artificial Neural Network (ANN) to predict student academic outcomes from enrollment, academic, and economic features. The notebook trains a TensorFlow/Keras multi-class classification model to classify each student as `Dropout`, `Enrolled`, or `Graduate`.

The complete workflow is implemented in `notebooks/ANN.ipynb`, including data loading, preprocessing, model training, visualization, and evaluation.

## Features ✨

- Loads the student dropout and academic success dataset from `data/`
- Checks dataset shape and missing values
- Removes selected non-essential columns before training
- Encodes the categorical target variable with `LabelEncoder`
- Splits data into training and testing sets using stratified sampling
- Standardizes numerical features with `StandardScaler`
- Builds a TensorFlow/Keras feedforward ANN
- Uses dropout layers and early stopping to reduce overfitting
- Plots training and validation loss
- Plots training and validation accuracy
- Evaluates performance with a classification report and confusion matrix

## Tech Stack 🛠️

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow/Keras
- Matplotlib
- Jupyter Notebook

## Project Structure 📁

```text
Student-Outcome-Prediction/
├── data/
│   └── students_dropout_academic_success.csv
├── models/
│   └── .gitkeep
├── notebooks/
│   └── ANN.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── modeling.py
│   ├── preprocessing.py
│   └── train.py
├── README.md
└── requirements.txt
```

## Dataset 📊

The notebook reads the dataset from:

```python
data = pd.read_csv("../data/students_dropout_academic_success.csv")
```

The target column is:

```text
target
```

Target classes:

- `Dropout`
- `Enrolled`
- `Graduate`

## Notebook Workflow 📒

The notebook follows these main steps:

1. Import required libraries
2. Load the dataset
3. Check missing values
4. Inspect dataset shape
5. Create a copy of the dataset
6. Drop selected columns
7. Separate features and target
8. Encode the target variable
9. Split data into train and test sets
10. Standardize features
11. Build the ANN model
12. Configure early stopping
13. Train the model
14. Plot loss and accuracy curves
15. Evaluate the model using classification metrics

## Preprocessing ⚙️

The notebook removes the following columns before training:

```python
remove_column = [
    "Mother qualification",
    "Father qualification",
    "Mother occupation",
    "Father occupation",
    "Marital Status",
    "Gender",
    "Nacionality",
    "International",
    "Displaced",
    "Educational special needs",
    "Application order",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (without evaluations)",
]
```

Then it creates:

```python
X = new_data.drop("target", axis=1)
y = new_data["target"]
```

The target labels are encoded with:

```python
y_encoded = LabelEncoder().fit_transform(y)
```

The data is split with:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y,
)
```

Feature scaling is applied using:

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

## Model Architecture 🧠

The ANN model used in the notebook is:

```python
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(3, activation="softmax"),
])
```

The model is compiled with:

```python
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
```

## Training ▶️

The notebook uses early stopping:

```python
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
    verbose=1,
)
```

Model training:

```python
history = model.fit(
    X_train_scaled,
    y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    verbose=1,
    callbacks=[early_stop],
)
```

## Evaluation 📈

The notebook evaluates the trained model using:

```python
y_pred_proba = model.predict(X_test_scaled)
y_pred = np.argmax(y_pred_proba, axis=1)

print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

It also plots:

- Training loss vs validation loss
- Training accuracy vs validation accuracy

## Installation ⚙️

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run 🚀

Start Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

```text
notebooks/ANN.ipynb
```

Run all notebook cells from top to bottom.

## Future Improvements 🚀

- Save the trained ANN model in `.keras` or `.h5` format
- Save the scaler and label encoder for inference
- Add a prediction script for new student records
- Move repeated notebook logic into reusable Python modules
- Add model performance comparison with classical ML algorithms
- Add automated tests for preprocessing steps
