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
                      "CatBoost" : CatBoostRegressor() , 
                      "AdaBoost Classifier" : AdaBoostRegressor()}

            model_report : dict = evaluate_model(x_train= x_train , y_train = y_train , x_test =x_test , y_test = y_test , models= models) 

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