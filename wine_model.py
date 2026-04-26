import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

print("Fetching Wine Data directly from UCI...")
# We use sep=';' because the CSV uses semicolons instead of commas
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(url, sep=';')

# 1. Create the Label (Supervision Problem)
# The original data scores wine from 3 to 8. We will convert this into a Classification problem.
# If quality is 7 or 8, it's 'Premium'. If it's below 7, it's 'Standard'.
df['category'] = df['quality'].apply(lambda x: 'Premium' if x >= 7 else 'Standard')

# 2. Define Features (X) and Label (y)
X = df.drop(['quality', 'category'], axis=1) # Drop the answers to create the feature set
y = df['category']

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the Supervised Model
print("Training Random Forest Classifier...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# 5. Evaluate
y_pred = rf.predict(X_test)
print(f"\nModel Accuracy: {accuracy_score(y_test, y_pred) * 100:.1f}%")

# 6. Find the 5 Wrong Samples
df_wrong = X_test[y_test != y_pred].copy()
df_wrong['Actual'] = y_test[y_test != y_pred]
df_wrong['Predicted'] = y_pred[y_test != y_pred]

print("\n--- 5 INCORRECT PREDICTIONS FOR ANALYSIS ---")
print(df_wrong[['alcohol', 'volatile acidity', 'Actual', 'Predicted']].head(5))