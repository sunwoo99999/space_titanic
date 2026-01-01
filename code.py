import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

# 1. Load data
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
df = pd.concat([train, test], axis=0).reset_index(drop=True)

# ---------------------------------------------------------
# 2. logical missing value imputation
# ---------------------------------------------------------

# Extract group number and surname
df['Group'] = df['PassengerId'].apply(lambda x: x.split('_')[0])
df['Surname'] = df['Name'].str.split().str[-1]

# [Rule 1] Same group always comes from the same HomePlanet
df['HomePlanet'] = df.groupby('Group')['HomePlanet'].transform(lambda x: x.ffill().bfill())
# [Rule 2] Same surname likely comes from the same planet
df['HomePlanet'] = df.groupby('Surname')['HomePlanet'].transform(lambda x: x.ffill().bfill())
df['HomePlanet'] = df['HomePlanet'].fillna(df['HomePlanet'].mode()[0])

# [Rule 3] If there is spending, cannot be in CryoSleep
spend_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
df.loc[df[spend_cols].sum(axis=1) > 0, 'CryoSleep'] = False

# [Rule 4] If in CryoSleep, all spending is 0
for col in spend_cols:
    df.loc[df['CryoSleep'] == True, col] = 0
    df[col] = df[col].fillna(df[col].median())

df['TotalSpent'] = df[spend_cols].sum(axis=1)
df.loc[df['TotalSpent'] > 0, 'CryoSleep'] = False
df['CryoSleep'] = df['CryoSleep'].fillna(df['CryoSleep'].mode()[0])

# [Rule 5] Same group shares the same cabin or is adjacent
df['Cabin'] = df.groupby('Group')['Cabin'].transform(lambda x: x.ffill().bfill())

# Cabin subdivision
df[['Deck', 'Num', 'Side']] = df['Cabin'].str.split('/', expand=True)
df['Num'] = pd.to_numeric(df['Num']).fillna(-1)
df['Deck'] = df['Deck'].fillna('U')
df['Side'] = df['Side'].fillna('U')


# 3. feature engineering

df['GroupSize'] = df.groupby('Group')['Group'].transform('count')
df['IsChild'] = (df['Age'] < 13).astype(int)
df['IsSolo'] = (df['GroupSize'] == 1).astype(int)

# Category encoding
cat_cols = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Deck', 'Side']
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

# Prepare training data
train_final = df[df['Transported'].notnull()].copy()
test_final = df[df['Transported'].isnull()].copy()

X = train_final.drop(['PassengerId', 'Cabin', 'Name', 'Transported', 'Group', 'Surname'], axis=1)
y = train_final['Transported'].astype(int)
X_test = test_final.drop(['PassengerId', 'Cabin', 'Name', 'Transported', 'Group', 'Surname'], axis=1)


# 4. 10-Fold cross-validation and ensemble learning

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
test_preds = []

print("Starting training (10-Fold Cross Validation)...")
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # Powerful Gradient Boosting model
    model = HistGradientBoostingClassifier(
        max_iter=1000, learning_rate=0.01, max_depth=8, 
        l2_regularization=0.5, early_stopping=True, random_state=42
    )
    
    model.fit(X_train, y_train)
    test_preds.append(model.predict_proba(X_test)[:, 1])

# Average results from 10 models (Voting effect)
final_avg = np.mean(test_preds, axis=0)
final_labels = (final_avg > 0.5).astype(bool)

# 5. Save submission file
submission = pd.DataFrame({'PassengerId': test['PassengerId'], 'Transported': final_labels})
submission.to_csv('final_master_submission.csv', index=False)
print("✅ Complete! Submit 'final_master_submission.csv'.")