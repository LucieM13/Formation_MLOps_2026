import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

# comment to check the CI-CD 
#1. Lire les données
data = pd.read_csv('data/customer_churn.csv')

#2. Séparer les informations clients et la cible à prédire
X = data[["Age","Account_Manager","Years","Num_Sites"]]
y=data['Churn']

model = LogisticRegression()
model.fit(X,y)

joblib.dump(model, "model/churn.pkl")
