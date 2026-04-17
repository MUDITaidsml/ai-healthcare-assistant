import { useState } from 'react';
import { Stethoscope, Activity, FileText, Upload, AlertCircle, Brain, CheckCircle } from 'lucide-react';
import './App.css';

function App() {
  const [activeTab, setActiveTab] = useState('diagnosis');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  // Diagnosis State
  const [problem, setProblem] = useState('');
  const [symptoms, setSymptoms] = useState('');

  // Image Upload State
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);

  const handleMouseMove = (e) => {
    const cards = document.getElementsByClassName("content-card");
    for (const card of cards) {
      const rect = card.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      card.style.setProperty("--mouse-x", `${x}px`);
      card.style.setProperty("--mouse-y", `${y}px`);
    }
  };

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const submitDiagnosis = async () => {
    if (!problem || !symptoms) {
      setError("Please fill in all fields");
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch('http://127.0.0.1:8000/api/v1/diagnosis/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          check_mode: "detailed",
          name: "User",
          age: 30,
          gender: "Other",
          chief_problem: problem,
          symptoms: symptoms
        })
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || "Analysis failed. Ensure Backend is running.");
      }
      const data = await response.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      setError("Connection Error: " + err.message);
    } finally {
      setLoading(false);
    }
  };

  const submitImage = async (endpoint) => {
    if (!selectedFile) {
      setError("Please select an image");
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch(`http://127.0.0.1:8000${endpoint}`, {
        method: 'POST',
        body: formData
      });

      if (!response.ok) throw new Error("Image analysis failed");
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const renderResult = () => {
    if (!result) return null;

    if (activeTab === 'diagnosis') {
      return (
        <div className="result-box">
          <div className="result-header">
            <Brain size={24} color="#f4f4f5" />
            <h2>Diagnosis: {result.diagnosis}</h2>
          </div>

          <div style={{ marginBottom: '1rem', color: '#a1a1aa' }}>
            Confidence: <span style={{ color: '#f4f4f5', fontWeight: 600 }}>{result.confidence || 'High'}</span>
            <span style={{ margin: '0 10px' }}>•</span>
            Severity: <span className="severity-badge">{result.severity?.toUpperCase()}</span>
          </div>

          <p style={{ lineHeight: '1.6', color: '#e4e4e7' }}>{result.description}</p>

          <div style={{ marginTop: '2rem' }}>
            <h3 style={{ fontSize: '1rem', marginBottom: '1rem' }}>Recommendations</h3>
            <ul style={{ paddingLeft: '1.2rem', color: '#d4d4d8' }}>
              {result.recommendations?.map((rec, i) => (
                <li key={i} style={{ marginBottom: '0.5rem' }}>{rec}</li>
              ))}
            </ul>
          </div>
        </div>
      );
    } else if (activeTab === 'xray') {
      return (
        <div className="result-box">
          <div className="result-header">
            <Activity size={24} color="#f4f4f5" />
            <h2>Result: {result.diagnosis}</h2>
          </div>
          <div style={{ color: '#a1a1aa', marginBottom: '1rem' }}>
            Confidence: <span style={{ color: '#f4f4f5', fontWeight: 600 }}>{result.confidence}</span>
          </div>

          {result.all_findings && (
            <div style={{ marginTop: '2rem' }}>
              <h3 style={{ fontSize: '1rem', marginBottom: '1rem' }}>Detailed Findings</h3>
              <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                {result.all_findings.map((f, i) => (
                  <span key={i} style={{
                    background: '#27272a',
                    padding: '4px 10px',
                    borderRadius: '4px',
                    fontSize: '0.85rem'
                  }}>
                    {f.finding}: {f.confidence.toFixed(1)}%
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      );
    } else {
      // Prescription Result
      return (
        <div className="result-box">
          <div className="result-header">
            <FileText size={24} color="#f4f4f5" />
            <h2>Prescription Details</h2>
          </div>

          <div className="medicines-list">
            <h3 style={{ fontSize: '1rem', marginBottom: '1rem' }}>Medicines Found</h3>
            {result.medicines?.length > 0 ? (
              <ul style={{ listStyle: 'none', padding: 0 }}>
                {result.medicines.map((med, i) => (
                  <li key={i} style={{
                    padding: '1rem 0',
                    borderBottom: '1px solid #27272a',
                    display: 'flex',
                    justifyContent: 'space-between'
                  }}>
                    <span style={{ fontWeight: 600, color: '#f4f4f5' }}>{med.name}</span>
                    <span style={{ color: '#a1a1aa' }}>{med.dosage || ''} {med.frequency || ''}</span>
                  </li>
                ))}
              </ul>
            ) : <p style={{ color: '#a1a1aa' }}>No specific medicines detected.</p>}
          </div>
        </div>
      );
    }
  };

  return (
    <div className="app-container" onMouseMove={handleMouseMove}>
      <header>
        <div className="logo-section">
          <h1>Medical Assistant</h1>
        </div>
      </header>

      <div className="tabs">
        <button
          className={`tab-btn ${activeTab === 'diagnosis' ? 'active' : ''}`}
          onClick={() => setActiveTab('diagnosis')}
        >
          <Brain size={18} /> Diagnosis
        </button>
        <button
          className={`tab-btn ${activeTab === 'xray' ? 'active' : ''}`}
          onClick={() => setActiveTab('xray')}
        >
          <Activity size={18} /> X-Ray
        </button>
        <button
          className={`tab-btn ${activeTab === 'prescription' ? 'active' : ''}`}
          onClick={() => setActiveTab('prescription')}
        >
          <FileText size={18} /> Prescription
        </button>
      </div>

      <div className="content-card">
        {activeTab === 'diagnosis' ? (
          <div className="form-section">
            <div className="input-group">
              <label>Chief Complaint</label>
              <input
                type="text"
                placeholder="e.g. Severe Headache"
                value={problem}
                onChange={(e) => setProblem(e.target.value)}
              />
            </div>
            <div className="input-group">
              <label>Detailed Symptoms</label>
              <textarea
                rows="4"
                placeholder="Describe your symptoms in detail..."
                value={symptoms}
                onChange={(e) => setSymptoms(e.target.value)}
              ></textarea>
            </div>
            <button
              className="action-btn"
              onClick={submitDiagnosis}
              disabled={loading}
            >
              {loading ? 'Analyzing...' : 'Analyze Symptoms'}
            </button>
          </div>
        ) : (
          <div className="form-section">
            <div className="upload-area" onClick={() => document.getElementById('fileInput').click()}>
              {previewUrl ? (
                <img src={previewUrl} alt="Preview" style={{ maxHeight: '300px', maxWidth: '100%', borderRadius: '8px' }} />
              ) : (
                <>
                  <Upload size={32} style={{ margin: '0 auto 1rem', display: 'block', color: '#52525b' }} />
                  <p>Click to select image</p>
                </>
              )}
              <input
                id="fileInput"
                type="file"
                hidden
                accept="image/*"
                onChange={handleFileSelect}
              />
            </div>

            {selectedFile && (
              <button
                className="action-btn"
                style={{ marginTop: '2rem', width: '100%' }}
                onClick={() => submitImage(activeTab === 'xray' ? '/api/v1/image/analyze-xray' : '/api/v1/prescription/analyze')}
                disabled={loading}
              >
                {loading ? 'Processing...' : `Analyze ${activeTab === 'xray' ? 'X-Ray' : 'Prescription'}`}
              </button>
            )}
          </div>
        )}

        {error && (
          <div style={{
            marginTop: '2rem',
            padding: '1rem',
            background: 'rgba(239, 68, 68, 0.1)',
            border: '1px solid #7f1d1d',
            borderRadius: '6px',
            color: '#fca5a5',
            fontSize: '0.9rem',
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem'
          }}>
            <AlertCircle size={18} />
            {error}
          </div>
        )}

        {renderResult()}
      </div>
    </div>
  );
}

export default App;
