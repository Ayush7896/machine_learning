import os
import numpy as np
import pandas as pd
import pickle

from sklearn.ensemble import GradientBoostingClassifier

# fetch the data from the data/features

train_data = pd.read_csv('./data/features/train_bow.csv')


X_train = train_data.drop('label', axis=1)
y_train = train_data['label']

# Define and train the model
clf = GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, max_depth=3, random_state=42)
clf.fit(X_train, y_train)

# save
pickle.dump(clf, open('model.pkl','wb'))
