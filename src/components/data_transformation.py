import sys
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder ,   StandardScaler 

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join("artifacts" , "preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        '''
        This function is responsible for data transformation
        '''
        try:
            numerical_features = ["WritingScore" , "ReadingScore"]
            categorical_features = ["Gender" , "Race_Ethnicity" , "ParentsEducation" , "Lunch" , "TestPrepCourse"]

            num_pipeline = Pipeline(steps = [("Imputer" , SimpleImputer(strategy = "median")) , 
                                             ("Scaler" , StandardScaler())])
            cat_pipeline = Pipeline(steps =[("Imputer" , SimpleImputer(strategy = "most_frequent")) , 
                                            ("Encoder" , OneHotEncoder(handle_unknown="ignore") ) ,
                                             ("Scaler" , StandardScaler(with_mean=False)) ])

            logging.info("Categorical columns Encoding completed")
            logging.info("Numeric columns Scaling completed")

            logging.info(f"Categorical Col : {categorical_features}")
            logging.info(f"Numerical col : {numerical_features}")

            preprocessor = ColumnTransformer([
                ("Numerical Pipeline" , num_pipeline , numerical_features) , 
                ("Categorical Pipeline" , cat_pipeline , categorical_features)
            ])

            return preprocessor

        except Exception as e:
            raise CustomException(e , sys)

    def initiate_data_transformation(self , train_path , test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Reading of train & test data completed")

            logging.info("Obtaining pre-processing object")

            preprocessor_obj = self.get_data_transformer_object()

            target_col_name = ["MathScore"]
            numerical_col = ["WritingScore" , "ReadingScore"]

            # Separating input features (X)
            input_feature_train_df = train_df.drop(columns=target_col_name)
            input_feature_test_df = test_df.drop(columns=target_col_name)

            # Separating target feature (y)
            target_feature_train_df = train_df[target_col_name]
            target_feature_test_df = test_df[target_col_name]

 
            logging.info(f"Applying preprocessing object on training dataframe and testing dataframe")

            input_feature_train_arr = preprocessor_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor_obj.transform(input_feature_test_df)

            train_arr =np.c_[ input_feature_train_arr , np.array(target_feature_train_df)]
            test_arr = np.c_[input_feature_test_arr , np.array(target_feature_test_df)]

            logging.info(f"Saved preprocessing object")

            save_object(
                file_path = self.data_transformation_config.preprocessor_obj_file_path , 
                obj = preprocessor_obj
            )
            
            return ( train_arr , test_arr , self.data_transformation_config.preprocessor_obj_file_path )


        except Exception as e:
            raise CustomException(e , sys)
