# 💡 Customer Churn Prediction using Artificial Neural Network (ANN)

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Keras](https://img.shields.io/badge/Keras-DeepLearning-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📘 Overview

Customer churn refers to customers discontinuing a company’s services — a critical issue in industries like telecom, where retaining customers is more cost-effective than acquiring new ones.  
This project leverages an **Artificial Neural Network (ANN)** built using **TensorFlow** and **Keras** to predict whether a customer is likely to churn based on demographic details, service subscriptions, and billing data.

The project demonstrates practical understanding of **data preprocessing**, **deep learning model design**, and **model evaluation** for binary classification tasks.

---

## 🧰 Tech Stack

- **Language:** Python  
- **Frameworks:** TensorFlow, Keras  
- **Libraries:** NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn  
- **Environment:** Google Colab / Jupyter Notebook  

---

## 🗂️ Dataset

- **Dataset Used:** Telco Customer Churn Dataset  
- **Source:** [Kaggle - Telco Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn)  
- **Target Variable:** `Churn` (Yes / No)  

### Key Features:
- Demographic: `gender`, `SeniorCitizen`, `Partner`, `Dependents`  
- Account Info: `tenure`, `Contract`, `PaymentMethod`  
- Services: `PhoneService`, `InternetService`, `StreamingTV`  
- Billing: `MonthlyCharges`, `TotalCharges`

---

## ⚙️ Data Preprocessing

The dataset was cleaned and transformed to ensure optimal model performance.

**Steps followed:**
1. Dropped irrelevant column: `customerID`
2. Converted `TotalCharges` from string → numeric
3. Handled missing and blank entries
4. Encoded categorical data:
   - Binary columns (`Yes`/`No`) → 1/0  
   - `gender`: Female → 1, Male → 0  
   - Multi-class categorical columns (`InternetService`, `Contract`, `PaymentMethod`) encoded using `LabelEncoder`
5. Split dataset into:
   - **Training set:** 80%
   - **Testing set:** 20%

✅ **Final Features:** 19  
✅ **Target Variable:** Churn (1 for Yes, 0 for No)

---

## 🧠 Model Architecture

python
from tensorflow import keras

model = keras.Sequential([
    keras.layers.Dense(19, input_shape=(19,), activation='relu'),
    keras.layers.Dense(10, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', 
              loss='binary_crossentropy', 
              metrics=['accuracy'])


MODEL TRAINING 
history = model.fit(
    x_train, 
    y_train, 
    epochs=100, 
    batch_size=32, 
    validation_split=0.2
)
During training, both accuracy and loss were monitored for training and validation sets.
As epochs increased, accuracy improved gradually, confirming that the ANN was learning effectively from the data.

🖥️ Hardware Note

Training was performed on Intel Iris Xe (CPU), which resulted in slower computation times per epoch.
Running this project on a GPU (like in Google Colab) can significantly reduce training time.

model.evaluate(x_test, y_test)

import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

📈 Results & Insights

The ANN successfully predicts customer churn with good accuracy.
Accuracy and loss trends show consistent improvement over epochs.
Key features affecting churn include tenure, contract type, payment method, and monthly charges.
Demonstrates how data preprocessing and encoding directly influence deep learning performance.

💡 Learnings
Gained practical experience in Deep Learning (ANNs) for binary classification.
Understood the imporTance of data cleaning, encoding, and normalization.
Learned to interpret accuracy/loss curves and optimize model performance.
Observed hardware impact — CPU vs GPU performance in TensorFlow training.


How to Run

Clone the repository
git clone https://github.com/your-username/churn-prediction-ann.git
cd churn-prediction-ann


Install required libraries
pip install -r requirements.txt


Run the Jupyter Notebook
jupyter notebook churn_prediction.ipynb


📜 License
This project is licensed under the MIT License — feel free to use, modify, and distribute with attribution.

✨ Author
👩‍💻 Namita Narang
📍 Data Science & Deep Learning Enthusiast
🔗 LinkedIn
 • 💻 GitHub
