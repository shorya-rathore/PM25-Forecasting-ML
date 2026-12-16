CONTENTS OF THIS FOLDER

CS771_Mini_Project_1_Report.pdf   Final report (6 pages, answers all questions).
solution_notebook.py (or .ipynb)  Single notebook covering Parts 0-5; runs top to bottom.
kanpur_hourly_clean.csv           Part 0 output: cleaned hourly Kanpur data with a flag
                                  column (ok / error_code / zero / stuck / dropped_sensor).
                                  Missing hours are left missing (no gap-filling).
forecast.py                       Part 5: defines forecast(history, issue_time).
model.pkl                         Part 5: fitted artifact loaded by forecast.py
                                  (Ridge alpha=1000, StandardScaler, 5/10/25-nearest-
                                  neighbour indices, k-means clusters, station mean, PCA).
bihar_stations.csv                Station coordinates, needed by the notebook (and kept
                                  with the submission as the assignment allows).
kanpur_daily_cycle.png            Figure 1 of the report  (written by the notebook).
lead_time_analysis.png            Figure 2 of the report  (written by the notebook).
part4_comparison_maps.png         Figure 3 of the report  (written by the notebook).

DATA FILES NEEDED TO RUN THE NOTEBOOK 
Place these in a folder called  data/  next to the notebook, OR directly in the
same folder as the notebook (the notebook checks both locations):

  kanpur_pm25_raw_jul_aug_2026.csv        (Part 0)
  bihar_pm25_hourly_jan_nov_2024.csv      (Parts 1-5)
  bihar_stations.csv                      (Parts 1-5)
  bihar_grid_005deg.csv                   (Part 4)
  bihar_boundary.csv                      (Part 4)

Requirements: Python 3.10+ with numpy, pandas, scikit-learn, matplotlib, joblib.
(model.pkl was saved with scikit-learn 1.9.0; use the same or a newer version to
avoid a version warning when it is loaded.)

  python solution_notebook.py          (or "Run All" if opened as a .ipynb)

