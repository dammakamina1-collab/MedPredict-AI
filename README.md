# MedPredict AI

MedPredict AI is a local learning workspace for the workflow in `Untitled2.ipynb`. It trains only K-Nearest Neighbors (KNN) and Decision Tree to classify `risk` as `0 = Low Risk` or `1 = High Risk`. The notebook's Google Drive path is not used; the API processes the CSV uploaded from the dashboard. The app includes no bundled patient data, sample predictions, or preset performance results.

> **Research and education only.** This project is not a medical device and is not validated for diagnosis, screening, treatment, or other clinical decisions. Model scores are not medical risk estimates.

## 1. What you need

- Python 3.10 or newer
- Node.js 18 or newer, with npm
- The source `human_vital_signs_dataset_2024.csv` from your own location, or a CSV already prepared with the notebook's ten feature columns plus `risk`.
- CSV uploads up to 100 MB (100 MiB; 104,857,600 bytes).

Your CSV should contain real, appropriately governed data. This app does not provide any medical data.

## 2. Start the API

Open a terminal in the project folder, then run these commands in PowerShell:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`; its interactive API reference is at `http://localhost:8000/docs`.

The first command moves into the API folder. The next creates an isolated Python environment so the packages for this project do not mix with other Python projects. The activation command selects that environment for this terminal, `pip install` downloads the API and machine-learning packages, and `uvicorn` starts the API server. Keep this terminal open while using the dashboard.

## 3. Start the React dashboard

Open a second terminal in the project folder:

```powershell
npm install
npm run dev
```

Open the local address Vite prints (normally `http://localhost:5173`). The frontend calls the API at `http://localhost:8000`. To use a different API address, create a `.env` file in the project root and set `VITE_API_BASE_URL` before starting Vite.

`npm install` downloads the React, Vite, Tailwind CSS, and icon packages listed for the frontend. `npm run dev` starts the dashboard. Keep this second terminal open too.

## 4. Use the workflow

1. **Upload:** choose the CSV. The API applies the notebook's preprocessing and shows a preview of the resulting feature columns and `risk` target.
2. **Preprocess:** derived/identifying fields are dropped; `Gender` becomes `gender_male` (`Female=0`, `Male=1`); `Risk Category` becomes `risk` (`Low Risk=0`, `High Risk=1`); the remaining columns are renamed to the notebook's feature names. Invalid values, missing values, and blood-pressure sanity-check failures produce clear errors. Duplicate rows are removed as in the notebook.
3. **Train:** select KNN, Decision Tree, or both. The split is fixed at 80/20 with `random_state=42` and `stratify=y`. KNN uses `StandardScaler` and 15 neighbors; Decision Tree uses `max_depth=5` and `random_state=42`.
4. **Review:** the API returns the classification report, accuracy, macro precision, macro recall, macro F1, and confusion matrix computed from the holdout rows.
5. **Predict:** enter all ten required feature values. Missing, nonnumeric, non-finite, or invalid binary values are rejected; the app does not impute or invent inputs.

In this workflow, a **feature** is an input column and the **target** is the class label to predict. The holdout is data set aside before training, so the app can report how each fitted pipeline performed on rows it did not train on. Macro precision, recall, and F1 calculate a score for each class and then average those class scores equally.

## Notebook feature order

`heart_rate`, `respiratory_rate`, `body_temperature`, `spo2`, `systolic_bp`, `diastolic_bp`, `age`, `gender_male`, `weight_kg`, `height_m`; target: `risk`.

The raw notebook CSV is expected to contain the six columns named in the notebook's drop list and, after those drops, the other eleven columns in the notebook's order. Upload-time preprocessing validates that shape before renaming. `StandardScaler` is part of the KNN pipeline, so it is fitted on the training split only and then applied to holdout and prediction inputs. The Decision Tree receives the unscaled features, matching the notebook.

## Privacy and limits

The API keeps the parsed dataset and fitted models in server memory for the lifetime of that process. It does not persist them to an application database or keep an application-managed copy of the raw CSV. FastAPI may buffer the incoming upload while it is being received. Use **Clear workspace** to remove the current dataset and its models from memory. Restarting the API also clears all in-memory state. This is a local educational prototype; it has no authentication, access controls, audit logging, clinical validation, or production deployment hardening.

## Project map

- `src/App.jsx` — dashboard and upload/train/predict interaction
- `src/lib/api.js` — browser-to-API requests
- `src/index.css` — Tailwind layers and visual design
- `backend/main.py` — upload, training, evaluation, prediction, and in-memory model routes
- `backend/ml_pipeline.py` — notebook-matched CSV preprocessing, KNN and Decision Tree training, classification report, and input validation
