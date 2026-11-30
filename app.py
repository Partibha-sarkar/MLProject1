from flask import Flask , request , render_template
import numpy as np
import pandas as pd
import sys

from sklearn.preprocessing import StandardScaler
from src.pipeline.predict_pipeline import CustomerData
from src.pipeline.predict_pipeline import PredictPipeline
from src.exception import CustomException
from src.logger import logging

application = Flask(__name__)
app = application

## Route for home page
@app.route('/')
def index():
    return render_template("index.html" , prediction = None)

@app.route("/predictdata" , methods = ['GET' , 'POST'])
def predict_datapoint():

    try :
        if request.method == 'GET':
            return render_template('home.html')
        else:
            data = CustomerData(Gender= request.form.get('Gender') ,
                                Race_Ethnicity= request.form.get("Race_Ethnicity") ,
                                ParentsEducation = request.form.get("ParentsEducation") ,
                                Lunch = request.form.get("Lunch") ,
                                TestPrepCourse= request.form.get("TestPrepCourse") ,
                                ReadingScore= request.form.get("ReadingScore") , 
                                WritingScore = request.form.get("WritingScore")
                                )

            # Convert input into dataframe
            pred_df = data.get_data_as_dataframe()
            print(pred_df)

            # Initialize prediction  Pipelines
            predict_pipeline = PredictPipeline()

            # generate prediction
            results = predict_pipeline.predict(pred_df)

            return render_template('home.html' , results = results[0])
        
    except Exception as e:
        return CustomException(e , sys)

if  __name__ =="__main__":
    
    print("Starting Flask Application...")
    app.run(host= "127.0.0.1" ,port = 5000 ,  debug = True , use_reloader = False)  #http://127.0.0.1:5000/predictdata
