# Generates a synthetic sample credit dataset for testing
import pandas as pd
import numpy as np
import os

os.makedirs('data', exist_ok=True)

n = 2000
rng = np.random.RandomState(42)

income = rng.normal(50000, 15000, n).clip(5000, 200000)
age = rng.normal(40, 12, n).clip(18, 80).astype(int)
loan_amount = rng.normal(15000, 8000, n).clip(1000, 100000)
current_debts = rng.normal(5000, 4000, n).clip(0, 50000)
num_late_payments = rng.poisson(0.5, n)
months_with_bank = rng.randint(6, 240, n)
employment_status = rng.choice(['employed','unemployed','self-employed'], n, p=[0.7,0.1,0.2])
credit_utilization = (loan_amount / (income + 1)).clip(0, 5)
savings_balance = rng.normal(8000, 10000, n).clip(0, 200000)
defaulted_before = rng.binomial(1, 0.08, n)

# A simple rule to generate target with noise
score = (
    -0.00002 * loan_amount +
    0.00001 * income -
    0.2 * num_late_payments -
    0.5 * defaulted_before -
    0.01 * credit_utilization +
    0.002 * savings_balance +
    0.001 * months_with_bank
)
prob_good = 1 / (1 + np.exp(-score))
rng2 = np.random.RandomState(101)
is_good = rng2.binomial(1, prob_good)

df = pd.DataFrame({
    'income': income,
    'age': age,
    'loan_amount': loan_amount,
    'current_debts': current_debts,
    'num_late_payments': num_late_payments,
    'months_with_bank': months_with_bank,
    'employment_status': employment_status,
    'credit_utilization': credit_utilization,
    'savings_balance': savings_balance,
    'defaulted_before': defaulted_before,
    'target_good': is_good
})

df.to_csv('data/sample_credit_data.csv', index=False)
print('Wrote data/sample_credit_data.csv with', len(df), 'rows')
