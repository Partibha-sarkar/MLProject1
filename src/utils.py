''' In an ML project, we keep commonly used functions inside utils.py so that we don't have to write the same code repeatedly.
'''
import os
import sys
import numpy as np
import pandas as pd
from src.exception import CustomException
from src.logger import logging
from sklearn.metrics import r2_score , mean_squared_error
from sklearn.model_selection import GridSearchCV
import dill

def save_object(file_path , obj):
    try:
        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path , exist_ok = True)

        with open(file_path , "wb") as file_obj:
            dill.dump(obj , file_obj)

    except Exception as e:
        raise CustomException(e , sys)

def load_object(file_path):
    try:
        with open(file_path , "rb") as file_obj:
            return dill.load(file_obj)

    except Exception as e:
        raise CustomException(e , sys)

def evaluate_model(x_train, y_train, x_test, y_test, models, params):
    try:
        report = {}

        for model_name, model in models.items():
            logging.info("Model training has started")

            model_params = params.get(model_name, {})
            if model_params:
                grid_search = GridSearchCV(
                    estimator=model,
                    param_grid=model_params,
                    cv=3,
                    verbose=0,
                    refit=True,
                )
                grid_search.fit(x_train, y_train)
                model = grid_search.best_estimator_
            else:
                model.fit(x_train, y_train)

            models[model_name] = model

            y_test_pred = model.predict(x_test)
            report[model_name] = r2_score(y_test, y_test_pred)

        return report

    except Exception as e:
        raise CustomException(e, sys)
        

