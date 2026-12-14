# Runs the whole analysis step by step. Each step can also be run alone, e.g. "python src/prepare.py".
# Settings (which experiment runs, RQ3 country, ...) are in config.py.

from describe import runDescribe
from experiment import runExperiments
from prepare import prepareData
from report import buildReport
from rq3 import runRq3
from unzipData import unzipData

if __name__ == "__main__":
    # 1. unzip the survey data in Data/ (skipped if it is already unzipped)
    unzipData()
    # 2. filters and cleaning -> results/survey_cleaned.csv
    prepareData()
    # 3. descriptive tables and figures
    runDescribe()
    # 4. cross-validation of all models, finished runs are skipped (all runs take about 1.5 hours)
    runExperiments()
    # 5. statistical tests, tables and figures from the experiment
    buildReport()
    # 6. RQ3: remote work in Germany
    runRq3()
