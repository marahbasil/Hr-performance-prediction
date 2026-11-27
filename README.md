# Adaptive HR Intelligence System: Predicting Employee Performance

A machine learning project that uses HR data to predict whether employees will meet their KPIs and to group employees into performance segments, so HR teams can step in early.

**Tools:** Python (pandas, NumPy) · scikit-learn · Logistic Regression · K-Means · Matplotlib · Seaborn

## Business question

Can a data-driven model spot early signs of weak performance so HR can offer support before problems grow?

## Data

17,000+ employee records with department, region, education, gender, recruitment channel, number of trainings, age, previous year rating, length of service, awards won, average training score and whether KPIs were met (over 80%).

## What I did

1. **Data cleaning:** filled missing `previous_year_rating` values with the median, dropped rows with missing education and one-hot encoded education levels.
2. **Classification:** trained a **Logistic Regression** model (80/20 train/test split) to predict `KPIs_met_more_than_80`.
3. **Clustering:** used **K-Means** (k = 3) on standardised features to segment employees into performance groups.
4. **Visualisation:** histograms, scatter plots, pair plots and cluster plots.

## Results

- The Logistic Regression model reached **~71% accuracy** on the test set.
- K-Means produced three employee groups with different ratings, training scores and awards, which HR could use for targeted training plans.

![K-Means clusters](kmeans_clusters.png)
![Previous year rating](rating_histogram.png)
![Feature pair plot](pairplot.png)

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python hr_performance_analysis.py
```

The script saves its charts to an `outputs/` folder. The full report is in `HR_Intelligence_Report.docx`.

