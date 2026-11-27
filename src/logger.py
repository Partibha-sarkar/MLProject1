import logging
import os
from datetime import datetime

# It records important information about your ML project
LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log" #strftime() converts the date and time into our preferred format& log is an file extension

# getcwd() means Get Current Working Directory & os.path.join - joins two paths correctly
#      SIMPLE ->> Creates a path pointing towards the logs folder inside your current working directory
logs_path = os.path.join(os.getcwd() , "logs")

# Creates logs folder( exist_ok = Folder doesn't exist → Create it & if Folder already exists → Continue.)
os.makedirs(logs_path , exist_ok= True)

LOG_FILE_PATH = os.path.join(logs_path , LOG_FILE)

logging.basicConfig( filename = LOG_FILE_PATH ,
                    format = "[%(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s", 
                    level = logging.INFO)

logger = logging.getLogger("ML Project")

if __name__=="__main__":
    logging.info("Logging has started !")