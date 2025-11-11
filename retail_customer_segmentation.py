import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Step 1: Load dataset
data = pd.read_csv("customer_segmentation.csv")
print(" Data Loaded Successfully!")
print(data.head())

# Step 2: Data cleaning
data.drop_duplicates(inplace=True)
data = data.dropna(subset=['InvoiceNo', 'CustomerID', 'Quantity', 'UnitPrice'])

# Step 3: Create Amount column
data['Amount'] = data['Quantity'] * data['UnitPrice']

# Step 4: Convert InvoiceDate to datetime
data['InvoiceDate'] = pd.to_datetime(data['InvoiceDate'], errors='coerce')
latest_date = data['InvoiceDate'].max()

# Step 5: Compute RFM (Recency, Frequency, Monetary)
rfm = data.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (latest_date - x.max()).days,
    'InvoiceNo': 'count',
    'Amount': 'sum'
}).reset_index()

rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

# Step 6: Visualize RFM Distribution
plt.figure(figsize=(10,4))
sns.boxplot(data=rfm[['Recency','Frequency','Monetary']])
plt.title('RFM Value Distribution')
plt.show()

# Step 7: Standardize RFM values
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency','Frequency','Monetary']])

# Step 8: Apply KMeans clustering
kmeans = KMeans(n_clusters=4, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Step 9: Label clusters
def label_cluster(row):
    if row['Cluster'] == 0:
        return ' Loyal Customers'
    elif row['Cluster'] == 1:
        return ' Frequent Buyers'
    elif row['Cluster'] == 2:
        return 'New Customers'
    else:
        return ' At-Risk Customers'

rfm['Customer_Type'] = rfm.apply(label_cluster, axis=1)

# Step 10: Pie chart visualization
plt.figure(figsize=(6,6))
rfm['Customer_Type'].value_counts().plot.pie(autopct='%1.1f%%', startangle=140)
plt.title('Customer Segment Distribution')
plt.ylabel('')
plt.show()

# Step 11: Export results
rfm.to_csv("segmented_customers.csv", index=False)
print("\n Segmentation Completed! File saved as segmented_customers.csv")


# Step 13: Cluster Visualization and Insights

# --- Cluster center analysis ---
rfm_cluster_summary = rfm.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean().round(2)
rfm_cluster_summary['Customer_Count'] = rfm['Cluster'].value_counts().sort_index().values
print("\n Cluster Summary:\n", rfm_cluster_summary)

# --- Plot Cluster Centers ---
plt.figure(figsize=(8,5))
rfm_cluster_summary[['Recency', 'Frequency', 'Monetary']].plot(kind='bar', figsize=(10,6))
plt.title('Average RFM Values by Cluster')
plt.xlabel('Cluster')
plt.ylabel('Average Value')
plt.legend(title='RFM Metrics')
plt.grid(True)
plt.show()

# --- Visualize Clusters with 2D Scatter ---
plt.figure(figsize=(8,6))
sns.scatterplot(x='Recency', y='Monetary', hue='Cluster', data=rfm, palette='tab10', s=70)
plt.title('Customer Segments based on Recency and Monetary Value')
plt.show()

# --- Pie Chart: Distribution of Clusters ---
plt.figure(figsize=(6,6))
rfm['Cluster'].value_counts().plot.pie(autopct='%1.1f%%', startangle=90, colors=sns.color_palette('pastel'))
plt.title('Customer Distribution by Segment')
plt.ylabel('')
plt.show()

# --- Save the final segmented data ---
rfm.to_csv("Final_Customer_Segments.csv", index=False)
print(" Final segmented data saved as 'Final_Customer_Segments.csv'")
