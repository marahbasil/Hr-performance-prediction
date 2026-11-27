import numpy as np
import pandas as pd 
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
os.makedirs("outputs", exist_ok=True)

emp_file = pd.read_csv("employees_dataset.csv")


df=pd.DataFrame(emp_file)
print(df.head())
print("\n") 

missing_value = pd.isnull(df).sum()
print(missing_value)
print("\n") 

print(df.isin(['other']))
missing_values= pd.isnull(df).sum()
print(missing_values)
print("\n") 


#Replace previous year rating by median
median= int(df['previous_year_rating'].median())
print(median)
print("\n") 
df['previous_year_rating'] = df['previous_year_rating'].fillna(median)
print(df['previous_year_rating'])
missing_values= pd.isnull(df).sum()
print(missing_values)
print("\n") 

#Replace the missing vaule education
df.dropna(subset=['education'], inplace=True)
print(df['education'].unique())
print("\n") 
missing_values= pd.isnull(df).sum()
print(missing_values)
print("\n") 

df_encoded = pd.get_dummies(df, columns=['education'])
education_columns = [col for col in df_encoded.columns if col.startswith("education_")]
print("Encoded Education Columns:", education_columns)
print(df_encoded[education_columns].head())



binarizer = preprocessing.Binarizer(threshold=2)
df['Year_Exp_binary'] = binarizer.fit_transform(np.array(df['previous_year_rating']).reshape(-1,1))
print(df[['previous_year_rating', 'Year_Exp_binary']])
print(df[['awards_won','KPIs_met_more_than_80']])



#Split the data into training and testing sets for classification tasks
X = df_encoded[['previous_year_rating', 'avg_training_score', 'awards_won', 
                'education_Bachelors', 'education_Masters & above', 'education_Below Secondary']]
y = df_encoded['KPIs_met_more_than_80']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)
print("\n") 
model = LogisticRegression()
model.fit(X_train, y_train)
# Predict
y_pred = model.predict(X_test)
# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

#statistical summary
print(df.describe())
print(df[["previous_year_rating", "avg_training_score", "KPIs_met_more_than_80"]].describe())


plt.figure(figsize=(8, 5))
sns.histplot(df['previous_year_rating'], bins=10)
plt.title('Histogram of Previous Year Rating')
plt.xlabel('Previous Year Rating')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig("outputs/rating_histogram.png", dpi=150, bbox_inches="tight")
plt.close("all")


plt.figure(figsize=(8, 5))
sns.scatterplot(x='no_of_trainings', y='KPIs_met_more_than_80', data=df, color='red')
plt.title('KPI vs. Number of Trainings')
plt.xlabel('Number of Trainings')
plt.ylabel('KPI Met > 80%')
plt.tight_layout()
plt.savefig("outputs/kpi_vs_trainings.png", dpi=150, bbox_inches="tight")
plt.close("all")


features = ['previous_year_rating', 'avg_training_score', 'awards_won', 'KPIs_met_more_than_80']
sns.pairplot(df[features], hue='KPIs_met_more_than_80')
plt.savefig("outputs/pairplot.png", dpi=150, bbox_inches="tight")
plt.close("all")

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Select features for clustering
clustering_features = df_encoded[['previous_year_rating', 'avg_training_score', 'awards_won', 
                'education_Bachelors', 'education_Masters & above', 'education_Below Secondary']]
scaler = StandardScaler()
scaled_features = scaler.fit_transform(clustering_features)

# Apply KMeans clustering
kmeans = KMeans(n_clusters=3, random_state=42)
df_encoded['Cluster'] = kmeans.fit_predict(scaled_features)

# Visualize Clusters
plt.figure(figsize=(8,5))
sns.scatterplot(x='previous_year_rating', y='avg_training_score', hue='Cluster', data=df_encoded, palette='Set1')
plt.title('KMeans Clustering of Employees')
plt.savefig("outputs/kmeans_clusters.png", dpi=150, bbox_inches="tight")
plt.close("all")
print(df_encoded.groupby('Cluster')[['previous_year_rating', 'avg_training_score', 'awards_won', 
                'education_Bachelors', 'education_Masters & above', 'education_Below Secondary']].mean())
