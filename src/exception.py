import sys
import logging
'''
EXCEPTION FILE DO :::::
Handle errors
Display meaningful error messages.
Identify which file caused the error.
Identify the line number where the error occurred.
Help developers debug problems
'''

def error_message_Detail(error , error_detail:sys):
    _, _, exc_tb = error_detail.exc_info()
    file_name = exc_tb.tb_frame.f_code.co_filename
    error_message = "Error occured in Python script name [{0}] line number [{1}] error message [{2}]".format(
        file_name , exc_tb.tb_lineno , str(error) )

    return error_message
    

class CustomException(Exception):

    def __init__(self , error_message , error_detail: sys):
        super().__init__(error_message)
        self.error_message =error_message_Detail(error_message , error_detail= error_detail)

    def __str__(self):
        return self.error_message

if __name__=="__main__":

    try:
        a = 1/0
    except Exception as e:
        logging.info("Divide by Zero")
        raise CustomException(e , sys)