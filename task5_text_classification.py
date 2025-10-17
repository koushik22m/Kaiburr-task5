# task5_text_classification.py

# ---------------------------
# Step 0: Import Libraries
# ---------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import nltk
import re

# ---------------------------
# Step 0.1: Check for NLTK stopwords
# ---------------------------
try:
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
except LookupError:
    print("Stopwords not found. Downloading now...")
    nltk.download('stopwords')
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))

# ---------------------------
# Step 1: Explanatory Data Analysis & Feature Engineering
# ---------------------------

# Load Dataset
df = pd.read_csv(r"C:\Users\krish\Downloads\complaints.csv\complaints.csv")  # <-- replace with your CSV path

# Quick EDA
print("First 5 rows:\n", df.head())
print("\nDataset Info:\n", df.info())
print("\nMissing Values:\n", df.isnull().sum())
print("\nProduct Counts:\n", df['Product'].value_counts())

# Map products to categories (0-3)
category_mapping = {
    'Credit reporting': 0,
    'Debt collection': 1,
    'Consumer Loan': 2,
    'Mortgage': 3
}
df['Category'] = df['Product'].map(category_mapping)

# Drop rows with null complaint text
df = df.dropna(subset=['Consumer complaint narrative'])

# Drop rows where mapping produced NaN in Category
df = df.dropna(subset=['Category'])
df['Category'] = df['Category'].astype(int)  # convert to integer type

# Plot category distribution
sns.countplot(x='Category', data=df)
plt.title("Category Distribution")
plt.show()

# ---------------------------
# Step 2: Text Pre-Processing
# ---------------------------

def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'[^a-z\s]', '', text)  # remove punctuation & numbers
    text = ' '.join([word for word in text.split() if word not in stop_words])  # remove stopwords
    return text

df['clean_text'] = df['Consumer complaint narrative'].apply(clean_text)

# ---------------------------
# Step 3: Selection of Multi-classification models
# ---------------------------

# Train/Test Split
X = df['clean_text']
y = df['Category']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Define models
models = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
}

# ---------------------------
# Step 4: Comparison of model performance
# ---------------------------

results = {}
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n{name} Classification Report:\n")
    print(classification_report(y_test, y_pred))

# Display model comparison
comparison_df = pd.DataFrame(list(results.items()), columns=['Model', 'Accuracy']).sort_values(by='Accuracy', ascending=False)
print("\nModel Performance Comparison:\n", comparison_df)

# ---------------------------
# Step 5: Model Evaluation (Confusion Matrix for best model)
# ---------------------------

best_model_name = comparison_df.iloc[0]['Model']
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test_tfidf)

cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[0,1,2,3], yticklabels=[0,1,2,3])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title(f"Confusion Matrix - {best_model_name}")
plt.show()

# ---------------------------
# Step 6: Prediction on New Complaint
# ---------------------------

new_complaint = ["I have been wrongly charged by my bank and need correction"]
new_complaint_clean = [clean_text(text) for text in new_complaint]
new_complaint_tfidf = tfidf.transform(new_complaint_clean)
pred_category = best_model.predict(new_complaint_tfidf)
print(f"\nPredicted Category for new complaint using {best_model_name}:", pred_category[0])
