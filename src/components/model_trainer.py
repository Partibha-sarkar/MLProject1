import os
import sys

import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")
from dataclasses import dataclass

from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostRegressor , GradientBoostingRegressor ,  RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score , mean_absolute_error , mean_squared_error

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object
from src.utils import evaluate_model

@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts" , "model.pkl")

class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self , train_arr , test_arr):

        try:
            logging.info("Spliting training and test input data")

            #train_df = pd.DataFrame(train_arr)
            #test_df = pd.DataFrame(test_arr)
            x_train , y_train = train_arr[: , :-1] , train_arr[: , -1]
            x_test, y_test = test_arr[:, :-1], test_arr[:, -1]

            models = { "Random Forest" : RandomForestRegressor() , 
                      "Decision Tree" : DecisionTreeRegressor() , 
                      "Gradient Boosting" : GradientBoostingRegressor() , 
                      "Linear Regressor" : LinearRegression() ,
                      "K-Neighbors" : KNeighborsRegressor() ,
                      "XGBRegressor" : XGBRegressor() , 
                      "CatBoost" : CatBoostRegressor(verbose = False) , 
                      "AdaBoost Classifier" : AdaBoostRegressor()}

            params = {

            "Decision Tree": {
                "criterion": ["squared_error", "friedman_mse", "absolute_error"],
                #"max_depth": [None, 2 , 5 , 8, 10 , 15],
                #"min_samples_split": [2, 5, 10, 15],
                #"min_samples_leaf": [1, 2, 4, 6],
                "max_features": [None, "sqrt", "log2"]
            },

            "Random Forest": {
                "n_estimators": [5 , 10 , 15 , 20],
                "max_depth": [None, 5, 10, 15, 20],
                #"min_samples_split": [2, 5, 10],
                #"min_samples_leaf": [1, 2, 4],
                "max_features": [1.0, "sqrt", "log2"]
            },

            "Gradient Boosting": {
                #"n_estimators": [100, 200, 300],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                #"max_depth": [3, 5, 7],
                #"min_samples_split": [2, 5, 10],
                #"min_samples_leaf": [1, 2, 4],
                "subsample": [0.7, 0.8, 0.9, 1.0]
            },

            "Linear Regressor": {},

            "K-Neighbors": {
                "n_neighbors": [3, 5, 7, 9, 11, 20],
                "weights": ["uniform", "distance"],
                #"algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
                #"p": [1, 2],
                #"leaf_size": [10, 20, 30, 40, 50]
            },

            "XGBRegressor": {
                "n_estimators": [8 , 6 , 32 , 64 , 128 , 256],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                #"max_depth": [3, 5, 7, 9],
                #"min_child_weight": [1, 3, 5, 7],
            },

            "CatBoost": {
                "iterations": [100, 200, 300, 500],
                "learning_rate": [0.01, 0.03, 0.05, 0.1],
                "depth": [4, 6, 8, 10],
            },

            "AdaBoost Classifier": {
                "n_estimators": [50, 100, 150],
                "learning_rate": [0.01, 0.05, 0.1, 0.5,],
                "loss": ["linear", "square"]
            }
            }
            model_report : dict = evaluate_model(x_train= x_train , y_train = y_train , x_test =x_test , y_test = y_test , models= models , params= params) 

            # To get best model score from Dict
            best_model_score = max(sorted(model_report.values()))

            # To get best model name from Dict
            best_model_name = list(model_report.keys())[list(model_report.values()).index(best_model_score)]

            best_model = models[best_model_name]

            if best_model_score<0.6:
                raise CustomException("No Best Model above 60% accuracy has found")
            else:
                logging.info("Best model found during Model Training")

            save_object(file_path= self.model_trainer_config.trained_model_file_path , 
                        obj = best_model)

            predicted = best_model.predict(x_test)
            test_r2 = r2_score(y_test , predicted)

            return test_r2
        
        except Exception as e:

            raise CustomException(e , sys)