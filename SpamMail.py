import pandas as pd 
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.naive_bayes import MultinomialNB 
from sklearn.metrics import classification_report 

# --- Load training data --- 
# training.csv should have columns: "label" (ham/spam) and "text" 
train_df = pd.read_csv("training.csv") 
train_df["label"] = train_df["label"].map({"ham": 0, "spam": 1}) 

# --- Load testing data --- 
# testing.csv should have the same format 
test_df = pd.read_csv("testing.csv") 
test_df["label"] = test_df["label"].map({"ham": 0, "spam": 1}) 

# --- Vectorize text --- 
vectorizer = TfidfVectorizer(stop_words="english") 
X_train = vectorizer.fit_transform(train_df["text"]) 
X_test = vectorizer.transform(test_df["text"]) 

# --- Train model --- 
model = MultinomialNB(alpha=0.5) 
model.fit(X_train, train_df["label"]) 

# --- Evaluate on test file --- 
y_pred = model.predict(X_test) 
print(classification_report(test_df["label"], y_pred, target_names=["ham", "spam"]))