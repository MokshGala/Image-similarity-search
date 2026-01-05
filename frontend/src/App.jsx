import { useState } from 'react';
import ImageUpload from './components/ImageUpload';
import ResultsGrid from './components/ResultsGrid';
import './App.css';

const API_URL = 'http://localhost:8000';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [searchTime, setSearchTime] = useState(null);
  const [error, setError] = useState(null);

  const handleImageSelect = (file) => {
    setSelectedFile(file);
    setResults([]);
    setError(null);
    setSearchTime(null);
  };

  const handleSearch = async () => {
    if (!selectedFile) {
      setError('Please select an image first');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);

      const response = await fetch(`${API_URL}/search`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || `Search failed: ${response.statusText}`);
      }

      const data = await response.json();
      setResults(data.similar_images);
      setSearchTime(data.search_time_ms);
    } catch (err) {
      setError(err.message);
      console.error('Search error:', err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      {/* Header */}
      <header className="header">
        <div className="header-content">
          <h1>
            <span className="header-icon">🔍</span>
            Image Similarity Search
          </h1>
          <p className="header-subtitle">
            AI-powered visual search using <strong>Triplet Networks</strong> + <strong>FAISS</strong>
          </p>
          <div className="header-badges">
            <span className="badge">TensorFlow</span>
            <span className="badge">ResNet50</span>
            <span className="badge">FastAPI</span>
            <span className="badge">React</span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="main">
        {/* Upload Section */}
        <section className="upload-section">
          <ImageUpload
            onImageSelect={handleImageSelect}
            onSearch={handleSearch}
            loading={loading}
          />

          {/* Error Message */}
          {error && (
            <div className="message error-message">
              <span className="message-icon">⚠️</span>
              <span>{error}</span>
            </div>
          )}

          {/* Success Message */}
          {!loading && results.length > 0 && searchTime && (
            <div className="message success-message">
              <span className="message-icon">✓</span>
              <span>
                Found {results.length} similar images in {searchTime}ms
              </span>
            </div>
          )}
        </section>

        {/* Results Section */}
        <ResultsGrid
          results={results}
          searchTime={searchTime}
          loading={loading}
        />

        {/* How It Works */}
        {results.length === 0 && !loading && (
          <section className="info-section">
            <h2>How It Works</h2>
            <div className="info-grid">
              <div className="info-card">
                <div className="info-icon">🧠</div>
                <h3>Triplet Learning</h3>
                <p>
                  Deep neural network learns visual similarity by comparing anchor, positive, and negative image triplets
                </p>
              </div>
              <div className="info-card">
                <div className="info-icon">📐</div>
                <h3>128-D Embeddings</h3>
                <p>
                  Images are mapped to compact 128-dimensional vectors that capture visual features
                </p>
              </div>
              <div className="info-card">
                <div className="info-icon">⚡</div>
                <h3>FAISS Search</h3>
                <p>
                  Lightning-fast similarity search across 88,000+ images in under 5 milliseconds
                </p>
              </div>
            </div>
          </section>
        )}
      </main>

      {/* Footer */}
      <footer className="footer">
        <div className="footer-content">
          <p className="footer-text">
            Built with ❤️ using Deep Learning & Full-Stack Engineering
          </p>
          <div className="footer-links">
            <a href="https://github.com/yourusername/image-similarity-system" target="_blank" rel="noopener noreferrer">
              GitHub
            </a>
            <span className="separator">•</span>
            <a href="https://linkedin.com/in/yourprofile" target="_blank" rel="noopener noreferrer">
              LinkedIn
            </a>
            <span className="separator">•</span>
            <a href="http://localhost:8000/docs" target="_blank" rel="noopener noreferrer">
              API Docs
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;