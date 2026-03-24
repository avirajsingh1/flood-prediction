# Flood Prediction System - Setup Guide

A comprehensive flood prediction system that combines rainfall, river water level, and historical flood data to predict flood risk across Indian states.

## 🏗️ Project Architecture

```
floooddd/
├── backend/                 # Node.js backend (placeholder - currently unused)
├── frontend/               # React frontend application
│   ├── src/
│   │   ├── App.jsx        # Main React component
│   │   ├── main.jsx       # React entry point
│   │   ├── index.css      # Global styles
│   │   └── App.css        # Component-specific styles
│   ├── package.json       # Node.js dependencies
│   └── index.html         # HTML template
├── dashboard/              # Streamlit dashboard (Python)
│   └── app.py            # Main dashboard application
├── models/                # Machine learning models
├── scripts/               # Data processing scripts
├── utils/                 # Utility functions
├── data/                  # Data storage
├── main.py               # CLI application
└── requirements.txt      # Python dependencies
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.8+** installed
- **Node.js 16+** and **npm** installed
- Git (for cloning)

### Step 1: Install Python Dependencies

```bash
# Navigate to project root
cd "c:\code files\floooddd"

# Install Python packages
pip install -r requirements.txt

# Install additional packages for dashboard
pip install streamlit plotly
```

### Step 2: Install Frontend Dependencies

```bash
# Navigate to frontend directory
cd frontend

# Install Node.js packages
npm install
```

### Step 3: Start the Applications

#### Option A: Start Both Applications (Recommended)

**Terminal 1 - Start Streamlit Dashboard:**
```bash
cd "c:\code files\floooddd"
python -m streamlit run dashboard/app.py --server.port 8501
```

**Terminal 2 - Start React Frontend:**
```bash
cd "c:\code files\floooddd\frontend"
npm run dev -- --port 3000
```

#### Option B: Start Applications Individually

**Streamlit Dashboard Only:**
```bash
cd "c:\code files\floooddd"
python -m streamlit run dashboard/app.py --server.port 8501
```
Access at: http://localhost:8501

**React Frontend Only:**
```bash
cd "c:\code files\floooddd\frontend"
npm run dev -- --port 3000
```
Access at: http://localhost:3000

### Step 4: Access the Applications

- **Streamlit Dashboard**: http://localhost:8501
  - Real-time flood monitoring
  - Historical data visualization
  - ML model predictions
  - Interactive charts and metrics

- **React Frontend**: http://localhost:3000
  - Modern web interface
  - State-wise flood risk cards
  - Risk level indicators
  - Responsive design

## 📋 Manual Startup Guide

### Windows (Command Prompt/PowerShell)

1. **Open Terminal 1** for Streamlit:
   ```cmd
   cd "c:\code files\floooddd"
   pip install -r requirements.txt
   pip install streamlit plotly
   python -m streamlit run dashboard/app.py --server.port 8501
   ```

2. **Open Terminal 2** for React:
   ```cmd
   cd "c:\code files\floooddd\frontend"
   npm install
   npm run dev -- --port 3000
   ```

### macOS/Linux

1. **Open Terminal 1** for Streamlit:
   ```bash
   cd "/path/to/floooddd"
   pip install -r requirements.txt
   pip install streamlit plotly
   streamlit run dashboard/app.py --server.port 8501
   ```

2. **Open Terminal 2** for React:
   ```bash
   cd "/path/to/floooddd/frontend"
   npm install
   npm run dev -- --port 3000
   ```

## 🔧 Configuration

### Environment Variables (Optional)

Create a `.env` file in the project root:

```env
# Streamlit Configuration
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=localhost

# React Configuration
REACT_APP_API_URL=http://localhost:8501
PORT=3000
```

### Custom Ports

To use different ports:

**Streamlit:**
```bash
python -m streamlit run dashboard/app.py --server.port 8080
```

**React:**
```bash
npm run dev -- --port 8081
```

## 📊 Data Pipeline (Optional)

To run the complete data pipeline and train ML models:

```bash
cd "c:\code files\floooddd"
python main.py --run-pipeline
```

This will:
1. Fetch rainfall data from IMD
2. Fetch river level data from CWC
3. Fetch historical flood events
4. Merge datasets
5. Train ML models
6. Generate predictions

## 🛠️ Development

### Running Individual Components

**CLI Dashboard Only:**
```bash
python main.py
```

**Data Pipeline Only:**
```bash
python scripts/run_pipeline.py
```

**Train Models Only:**
```bash
python models/train_random_forest.py
python models/train_lstm.py
```

### File Structure Details

- **`dashboard/app.py`**: Streamlit dashboard with real-time monitoring
- **`frontend/src/App.jsx`**: React frontend main component
- **`main.py`**: CLI application for running the full pipeline
- **`models/`**: ML model training and prediction scripts
- **`scripts/`**: Data fetching and processing utilities
- **`utils/`**: Helper functions for data manipulation

## 🔍 Troubleshooting

### Common Issues

1. **Port Already in Use**
   ```bash
   # Find process using port
   netstat -ano | findstr :8501
   
   # Kill process (replace PID)
   taskkill /PID <PID> /F
   ```

2. **Module Not Found Errors**
   ```bash
   # Reinstall Python dependencies
   pip install -r requirements.txt --force-reinstall
   
   # Reinstall Node dependencies
   cd frontend
   rm -rf node_modules package-lock.json
   npm install
   ```

3. **Streamlit Not Starting**
   ```bash
   # Install streamlit explicitly
   pip install streamlit
   
   # Check installation
   streamlit --version
   ```

4. **React Build Errors**
   ```bash
   # Clear npm cache
   npm cache clean --force
   
   # Reinstall dependencies
   cd frontend
   npm install
   ```

5. **Data Loading Issues**
   ```bash
   # Run data pipeline first
   python main.py --run-pipeline
   ```

### Getting Help

1. Check terminal output for error messages
2. Ensure all dependencies are installed
3. Verify ports are not blocked by firewall
4. Check Python and Node.js versions

## 📚 Additional Resources

- **Streamlit Documentation**: https://docs.streamlit.io/
- **React Documentation**: https://react.dev/
- **Vite Documentation**: https://vitejs.dev/
- **Project Data Sources**:
  - IMD (India Meteorological Department): https://mausam.imd.gov.in
  - CWC (Central Water Commission): https://cwc.gov.in
  - IFI-Impacts Dataset: https://zenodo.org/records/16994648

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is for educational and research purposes. Please respect data source licenses and attribution requirements.

---

**Note**: The React frontend is currently a demonstration interface. In production, it would connect to a proper REST API backend for real-time data integration.
