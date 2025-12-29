import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import seaborn as sns
import numpy as np
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"]='2'

df=pd.read_csv('train.csv')
y=pd.read_csv('test.csv')
# print(data.head())

#intilizing to label encoding
le=LabelEncoder()

quality_map={
       'Ex' : 5,
       'Gd' : 4,
       'TA' : 3,
       'Fa' : 2,
       'Po' : 1,
       'None': 0,
}

# 1. The List of columns to fix
ordinal_cols = ['ExterQual', 'ExterCond', 'KitchenQual', 'HeatingQC','BsmtQual',
                'BsmtCond','FireplaceQu','GarageQual','GarageCond','PoolQC']

for col in ordinal_cols:
    df[col].fillna(value='None',inplace=True)
    df[col]=df[col].map(quality_map)

# print(df[ordinal_cols].head())

#print(df.columns)
X=df.drop(columns=['SalePrice'])
y=df['SalePrice']
#print(X.shape,y.shape)

# Show me only the columns that are NOT numbers
#print(X.select_dtypes(include=['object']).columns)
text_cols=X.select_dtypes(include=['object']).columns

for col in text_cols:
    X[col]=X[col].fillna("Missing")

X=pd.get_dummies(X,columns=text_cols,drop_first=True)
# print(f"New shape of X: {X.shape}")

# columns still have missing values
# missing=X.isnull().sum()
# print(missing[missing>0])

imputer = SimpleImputer(strategy='median')
X_imputed=pd.DataFrame(imputer.fit_transform(X),columns=X.columns)

# print(f"Total Missing Values: {X_imputed.isnull().sum().sum()}")

# Train & Predict
X_train,X_test,y_train,y_test=train_test_split(X_imputed,y,test_size=0.2,random_state=42)
# Defifning the model
# model = LinearRegression() Linear regression tries to find a linear pattern.A house as much as 2 times other house can be interpreted differently

model = RandomForestRegressor(n_estimators=100, random_state=42)

model.fit(X_train,y_train)

# Predict and evaluate
predictions=model.predict(X_test)
# Calculate RMSE 
rmse=np.sqrt(mean_squared_error(y_test,predictions))
print(f"My Model is off by approx: ${rmse:,.0f}")

# Getting the "Importance" numbers from the model
importances=model.feature_importances_

# Matching and sorting
feature_name=X_train.columns
feature_importance_df=pd.DataFrame({'Feature':feature_name,'Importance':importances})

top_features=feature_importance_df.sort_values(by='Importance',ascending=False).head(10)

# Visualize
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=top_features)
plt.title('What Actually Drives House Prices?')
plt.show()