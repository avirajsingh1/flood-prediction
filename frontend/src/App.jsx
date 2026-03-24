import { useState, useEffect } from 'react'
import './App.css'

function App() {
  const [floodData, setFloodData] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    // Simulate fetching data - in real app this would hit your backend API
    setTimeout(() => {
      setFloodData({
        states: [
          { name: 'Maharashtra', rainfall: 120, riverLevel: 4.2, risk: 'HIGH', probability: 0.75 },
          { name: 'Kerala', rainfall: 85, riverLevel: 3.1, risk: 'MODERATE', probability: 0.45 },
          { name: 'Uttar Pradesh', rainfall: 45, riverLevel: 2.3, risk: 'LOW', probability: 0.15 },
        ],
        lastUpdated: new Date().toLocaleString()
      })
      setLoading(false)
    }, 1000)
  }, [])

  if (loading) {
    return (
      <div className="loading">
        <h1>Flood Prediction System</h1>
        <p>Loading flood data...</p>
      </div>
    )
  }

  return (
    <div className="App">
      <header className="App-header">
        <h1>🌊 Real-Time Flood Monitoring System</h1>
        <p>Last updated: {floodData.lastUpdated}</p>
      </header>
      
      <main className="dashboard">
        <div className="cards-container">
          {floodData.states.map((state, index) => (
            <div key={index} className={`state-card risk-${state.risk.toLowerCase()}`}>
              <h3>{state.name}</h3>
              <div className="metrics">
                <div className="metric">
                  <span className="label">Rainfall:</span>
                  <span className="value">{state.rainfall} mm</span>
                </div>
                <div className="metric">
                  <span className="label">River Level:</span>
                  <span className="value">{state.riverLevel} m</span>
                </div>
                <div className="metric">
                  <span className="label">Risk Level:</span>
                  <span className="value risk-badge">{state.risk}</span>
                </div>
                <div className="metric">
                  <span className="label">Probability:</span>
                  <span className="value">{(state.probability * 100).toFixed(1)}%</span>
                </div>
              </div>
            </div>
          ))}
        </div>
        
        <div className="info-section">
          <h2>System Information</h2>
          <p>This dashboard provides real-time flood risk predictions across Indian states.</p>
          <p>Data sources: IMD (rainfall), CWC (river levels), IFI-Impacts (historical flood events)</p>
          <div className="legend">
            <h3>Risk Levels:</h3>
            <div className="legend-item">
              <span className="legend-color high"></span>
              <span>High Risk (≥60% probability)</span>
            </div>
            <div className="legend-item">
              <span className="legend-color moderate"></span>
              <span>Moderate Risk (30-60% probability)</span>
            </div>
            <div className="legend-item">
              <span className="legend-color low"></span>
              <span>Low Risk (&lt;30% probability)</span>
            </div>
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
