# Spaceship Titanic - Kaggle Competition

## Overview

This project contains a machine learning solution for the Kaggle Spaceship Titanic competition. The goal is to predict which passengers were transported to an alternate dimension during the Spaceship Titanic's collision with a spacetime anomaly.

## Project Structure

```
space_titanic/
├── code.py                          # Main training and prediction script
├── train.csv                        # Training dataset
├── test.csv                         # Test dataset
├── sample_submission.csv            # Sample submission format
├── final_submission.csv             # Generated submission file
└── catboost_info/                   # CatBoost model artifacts
```

## Approach

### 1. Data Loading

- Loads train and test datasets
- Concatenates both datasets for unified preprocessing

### 2. Logical Missing Value Imputation

The solution implements five logical rules for data imputation:

- Rule 1: Same group always comes from the same HomePlanet
- Rule 2: Same surname likely comes from the same planet
- Rule 3: If there is spending, cannot be in CryoSleep
- Rule 4: If in CryoSleep, all spending is 0
- Rule 5: Same group shares the same cabin or is adjacent

### 3. Feature Engineering

Key engineered features:

- GroupSize: Number of passengers in the same group
- IsChild: Binary flag for passengers under 13 years old
- IsSolo: Binary flag for solo travelers
- TotalSpent: Sum of all spending categories
- Deck, Num, Side: Cabin subdivision features

### 4. Model Training

- Algorithm: HistGradientBoostingClassifier
- Validation: 10-Fold Stratified Cross-Validation
- Ensemble: Averaging predictions from 10 models

Model hyperparameters:

- max_iter: 1000
- learning_rate: 0.01
- max_depth: 8
- l2_regularization: 0.5
- early_stopping: True
- random_state: 42

## Requirements

```
pandas
numpy
scikit-learn
```

## Usage

Run the main script to train the model and generate predictions:

```bash
python code.py
```

This will create `final_master_submission.csv` which can be submitted to Kaggle.

## Data Description

### Input Features

- PassengerId: Unique ID for each passenger
- HomePlanet: Planet of departure
- CryoSleep: Whether passenger was in suspended animation
- Cabin: Cabin number (Deck/Num/Side)
- Destination: Planet of destination
- Age: Age of passenger
- VIP: VIP service status
- RoomService, FoodCourt, ShoppingMall, Spa, VRDeck: Spending amounts
- Name: Passenger name

### Target Variable

- Transported: Whether passenger was transported to another dimension (binary)

## Output

The script generates `final_master_submission.csv` with the following format:

- PassengerId: Passenger identifier
- Transported: Predicted binary outcome

## Performance

The model uses 10-fold cross-validation with ensemble averaging to improve prediction stability and reduce overfitting.
