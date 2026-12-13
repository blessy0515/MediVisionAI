import React, { useState } from 'react';
import '../styles/ResultsPage.css';

const CLASS_STYLE = {
  'Normal': 'diagnosis-normal',
  'Bacterial Pneumonia': 'diagnosis-bacterial',
  'Viral Pneumonia': 'diagnosis-viral',
};

const ResultsPage = ({ results }) => {
  const [selected, setSelected] = useState(0);
  const items = Array.isArray(results) ? results : results ? [results] : [];

  if (items.length === 0) {
    return (
      <div className="page-content active">
        <div className="page-header">
          <h1 className="page-title">Analysis Results</h1>
          <p className="page-description">
            View detailed AI analysis results and diagnostic insights
          </p>
        </div>
        <div className="card">
          <div className="no-results">
            <div className="no-results-icon">🔬</div>
            <h3>No Analysis Yet</h3>
            <p>Upload and analyze images to see results here</p>
          </div>
        </div>
      </div>
    );
  }

  const result = items[Math.min(selected, items.length - 1)];
  const diagnosisClass = CLASS_STYLE[result.diagnosis] || 'diagnosis-viral';
  const probabilities = Object.entries(result.probabilities || {}).sort((a, b) => b[1] - a[1]);
  const offLungs = typeof result.lung_focus === 'number' && result.lung_focus < 0.7;

  return (
    <div className="page-content active">
      <div className="page-header">
        <h1 className="page-title">Analysis Results</h1>
        <p className="page-description">
          AI-powered diagnostic analysis completed{result.model ? ` · model: ${result.model}` : ''}
        </p>
      </div>

      {items.length > 1 && (
        <div className="result-tabs">
          {items.map((item, i) => (
            <button
              key={i}
              className={`result-tab ${i === selected ? 'active' : ''}`}
              onClick={() => setSelected(i)}
            >
              <img src={item.image} alt="" />
              <span>Image {i + 1}: {item.diagnosis}</span>
            </button>
          ))}
        </div>
      )}

      <div className="results-grid">
        <div className="card">
          <h2 className="card-title">
            <span>🖼️</span>
            Original Image
          </h2>
          <div className="result-image-container">
            <img src={result.image} alt="Original X-Ray" className="result-image" />
          </div>
        </div>

        <div className="card">
          <h2 className="card-title">
            <span>🔥</span>
            Grad-CAM Explanation
          </h2>
          <div className="result-image-container">
            {result.gradcam ? (
              <img src={result.gradcam} alt="Grad-CAM heatmap" className="result-image" />
            ) : (
              <p className="heatmap-missing">No heatmap returned for this image.</p>
            )}
          </div>
          <p className="heatmap-note">
            Warm colours mark the regions that contributed most to the
            prediction <strong>{result.gradcam_class || result.diagnosis}</strong>.
            Grad-CAM shows where the model looked, not proof of disease.
          </p>
          {offLungs && (
            <p className="heatmap-warning">
              ⚠️ Most of the attention falls near the image edges rather than the lung fields
              (focus {(result.lung_focus * 100).toFixed(0)}%). Treat this prediction with extra caution.
            </p>
          )}
        </div>

        <div className="card diagnosis-card">
          <h2 className="card-title">
            <span>⚕️</span>
            Diagnosis
          </h2>
          <div className="diagnosis-content">
            <span className={`diagnosis-badge ${diagnosisClass}`}>
              {result.diagnosis}
            </span>

            <h4 style={{ margin: '1rem 0 0.5rem' }}>Confidence Level</h4>
            <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
              <div style={{ flex: 1 }}>
                <div className="confidence-bar">
                  <div className="confidence-fill" style={{ width: `${result.confidence}%` }}></div>
                </div>
              </div>
              <div className="confidence-percentage">{result.confidence}%</div>
            </div>

            {probabilities.length > 0 && (
              <div className="probability-list">
                <h4>Class probabilities</h4>
                {probabilities.map(([label, p]) => (
                  <div className="probability-row" key={label}>
                    <span className="probability-label">{label}</span>
                    <div className="probability-track">
                      <div
                        className={`probability-fill ${CLASS_STYLE[label] || ''}`}
                        style={{ width: `${(p * 100).toFixed(1)}%` }}
                      ></div>
                    </div>
                    <span className="probability-value">{(p * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            )}

            <div className="recommendation-box">
              <h4>📌 Recommendation</h4>
              <p>
                {result.diagnosis === 'Normal'
                  ? 'No signs of pneumonia detected. Continue routine monitoring.'
                  : 'Suspected pneumonia detected. Immediate doctor review recommended for confirmation and treatment plan.'}
                {result.confidence < 70 && ' The model is uncertain about this image; a specialist review is especially important.'}
              </p>
            </div>

            {result.disclaimer && <p className="model-disclaimer">{result.disclaimer}</p>}
          </div>
        </div>
      </div>
    </div>
  );
};

export default ResultsPage;
