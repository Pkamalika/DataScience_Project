from flask import Flask, render_template, jsonify, request
import pandas as pd
import json

app = Flask(__name__)

# Load the segmented customer data
df = pd.read_csv('Final_Customer_Segments.csv')

@app.route('/')
def index():
    """Render the main dashboard page"""
    return render_template('index.html')

@app.route('/api/segments')
def get_segments():
    """Get customer segment distribution"""
    segment_counts = df['Customer_Type'].value_counts().to_dict()
    return jsonify(segment_counts)

@app.route('/api/cluster-summary')
def get_cluster_summary():
    """Get cluster summary statistics"""
    cluster_summary = df.groupby('Cluster').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean',
        'CustomerID': 'count'
    }).round(2)
    
    cluster_summary.columns = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary', 'Customer_Count']
    cluster_summary = cluster_summary.reset_index()
    
    return jsonify(cluster_summary.to_dict(orient='records'))

@app.route('/api/customer-type-summary')
def get_customer_type_summary():
    """Get summary by customer type"""
    type_summary = df.groupby('Customer_Type').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean',
        'CustomerID': 'count'
    }).round(2)
    
    type_summary.columns = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary', 'Customer_Count']
    type_summary = type_summary.reset_index()
    
    return jsonify(type_summary.to_dict(orient='records'))

@app.route('/api/customers')
def get_customers():
    """Get all customer data"""
    # Get pagination parameters
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 50))
    
    # Calculate start and end indices
    start = (page - 1) * per_page
    end = start + per_page
    
    # Get paginated data
    customers = df.iloc[start:end].to_dict(orient='records')
    
    return jsonify({
        'customers': customers,
        'total': len(df),
        'page': page,
        'per_page': per_page,
        'total_pages': (len(df) + per_page - 1) // per_page
    })

@app.route('/api/rfm-scatter')
def get_rfm_scatter():
    """Get RFM scatter plot data"""
    scatter_data = df[['Recency', 'Frequency', 'Monetary', 'Cluster', 'Customer_Type']].to_dict(orient='records')
    return jsonify(scatter_data)

@app.route('/api/statistics')
def get_statistics():
    """Get overall statistics"""
    stats = {
        'total_customers': int(len(df)),
        'total_revenue': float(df['Monetary'].sum()),
        'avg_recency': float(df['Recency'].mean()),
        'avg_frequency': float(df['Frequency'].mean()),
        'avg_monetary': float(df['Monetary'].mean()),
        'segments': int(df['Cluster'].nunique())
    }
    return jsonify(stats)

if __name__ == '__main__':
    app.run(debug=True, port=5000)

