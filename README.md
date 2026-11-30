# Dataset

**Bank Customer Churn** (`Churn_Modelling.csv`) from Kaggle: 10,000 customers, 14 columns, target = `Exited` (1 = customer left).

## Download
1. Open https://www.kaggle.com/adammaus/predicting-churn-for-bank-customers. If that page has moved, search Kaggle for **"Churn_Modelling.csv"**; several mirrors carry the same file.
2. Download and unzip it.
3. Place the file here as: `data/Churn_Modelling.csv`

## Columns
| Column | Description |
|---|---|
| RowNumber, CustomerId, Surname | Identifiers (not used for modelling) |
| CreditScore | Customer credit score |
| Geography | Country (France / Germany / Spain) |
| Gender | Male / Female |
| Age | Age in years |
| Tenure | Years as a customer |
| Balance | Account balance |
| NumOfProducts | Number of bank products held |
| HasCrCard | Has a credit card (1/0) |
| IsActiveMember | Active customer (1/0) |
| EstimatedSalary | Estimated annual salary |
| **Exited** | **Target: 1 = churned, 0 = retained** |

The pipeline checks for all of these columns and stops with a clear message if any are missing.
