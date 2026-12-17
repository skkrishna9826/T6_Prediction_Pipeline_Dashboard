# T6: Build a prediction pipeline and expose the model through a usable API/dashboard

- **Intern:** Krishnan S
- **Domain:** Data Science with Python (26T-M2-DSP)
- **Project:** 26T-M2-DSP-P02, Lead Conversion Prediction
- **Main output:** Deployable ML solution (Gradio dashboard and API)

## Goal
Turn the tuned model into a tool a sales team can use: enter a client's details and get a lead score.

## What was done
- The user enters 11 details; the other inputs use typical values (median or most common) from the data.
- The pipeline builds the engineered features, encodes the columns like the training data and runs the tuned model.
- The dashboard shows a lead score out of 100 and a priority: HIGH (70 or more), MEDIUM (50 to 69) or LOW (below 50).
- Senior clients (over 60) are flagged for manual review, because of the T5 finding.
- A Gradio app exposes the same function as a web page and as an API endpoint named predict.

## Dataset
Public [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) data (bank-additional-full.csv) from a Portuguese bank's phone campaigns. It is not company data.

## Results
Example test: a 38-year-old married admin worker (university degree, contacted by cellular in May, 2 calls this campaign, never contacted before, nr.employed 5191) scored 28/100, priority LOW.

![Figure 1: The dashboard showing a LOW priority lead.](images/dashboard.png)
*Figure 1: The dashboard showing a LOW priority lead.*

The public link made by share=True is temporary and works only while the Colab session runs. To open the dashboard, run the notebook (or python app.py) and use the link it prints.

Limits: scores come from a class-balanced model and are not true probabilities; the model was trained on Portuguese bank data from 2008 to 2010 and would need retraining on real company leads.

## Files
- `T6_Prediction_Pipeline_Dashboard.ipynb`
- `app.py`
- `T6_Report.pdf`
- `images/dashboard.png`
- `requirements.txt`

Data files that are not stored here: clean_data.csv and best_model.pkl next to app.py, from the Colab file panel.

## How to run
1. Open the notebook in Google Colab (or Jupyter).
2. Run all cells from top to bottom. The Setup cell rebuilds the files from earlier tasks if they are missing, and downloads the dataset if needed.
3. Install the packages in `requirements.txt` first if you run it on your own computer: `pip install -r requirements.txt`.

To run the dashboard as a script instead: put `clean_data.csv` and `best_model.pkl` next to `app.py`, then run `python app.py`. The public link it prints is temporary.

## Notes
- Everything is for learning and the internship; the model should support decisions, not make them alone.
- The data is from 2008 to 2010, so a real use would need retraining on current company data.
