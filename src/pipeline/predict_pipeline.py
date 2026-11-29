import sys
import numpy as np
import pandas as pd
from src.exception import CustomException
from src.utils import load_object

class PredictPipeline:

    def _init__(self):
        pass

    def predict(self , features):

        try :
            model_path = r"artifacts\model.pkl"
            preprocessor_path = r"artifacts\preprocessor.pkl"
            model = load_object(file_path = model_path)
            preprocessor = load_object(file_path = preprocessor_path)
            data_scaled = preprocessor.transform(features)
            preds = model.predict(data_scaled)
            
            return preds
        
        except Exception as e:
            raise CustomException(e , sys)

class CustomerData:
    def __init__(
        self,
        Gender,
        Race_Ethnicity,
        ParentsEducation,
        Lunch,
        TestPrepCourse,
        ReadingScore ,
        WritingScore
    ):

        self.Gender = Gender
        self.Race_ethnicity = Race_Ethnicity
        self.ParentsEducation = ParentsEducation
        self.Lunch = Lunch
        self.TestPrepCourse = TestPrepCourse
        self.ReadingScore = ReadingScore
        self.WritingScore = WritingScore

    def get_data_as_dataframe(self):

        try:

            custom_data_input_dict = {

                "Gender": [self.Gender],
                "Race_Ethnicity": [self.Race_ethnicity],
                "ParentsEducation": [self.ParentsEducation],
                "Lunch": [self.Lunch],
                "TestPrepCourse": [self.TestPrepCourse],
                "ReadingScore": [self.ReadingScore] ,
                "WritingScore" : [self.WritingScore]
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise CustomException(e, sys)
    
