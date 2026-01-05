import { useState } from 'react';
import './ResultsGrid.css';

function ResultsGrid({ results, searchTime, loading }) {
  const [selectedImage, setSelectedImage] = useState(null);
  const [imageErrors, setImageErrors] = useState({});

  const handleImageError = (imageId) => {
    setImageErrors((prev) => ({
      ...prev,
      [imageId]: true,
    }));
  };

  const handleImageClick = (result) => {
    setSelectedImage(result);
  };

  const closeModal = () => {
    setSelectedImage(null);
  };

  if (loading) {
    return (
      <div className="results-loading">
        <div className="loading-spinner"></div>
        <p>Searching for similar images...</p>
      </div>
    );
  }

  if (!results || results.length === 0) {
    return null;
  }

  return (
    <div className="results-container">
      {/* Header */}
      <div className="results-header">
        <h2>
          <span className="results-icon">✨</span>
          Similar Images Found
        </h2>
        <div className="results-meta">
          <span className="results-count">{results.length} results</span>
          {searchTime && (
            <span className="results-time">
              <span className="time-icon">⚡</span>
              {searchTime}ms
            </span>
          )}
        </div>
      </div>

      {/* Grid */}
      <div className="results-grid">
        {results.map((result, index) => (
          <div
            key={result.image_id}
            className="result-card"
            onClick={() => handleImageClick(result)}
          >
            {/* Rank Badge */}
            <div className="rank-badge">#{index + 1}</div>

            {/* Image */}
            <div className="result-image-wrapper">
              {imageErrors[result.image_id] ? (
                <div className="image-error">
                  <span className="error-icon">🖼️</span>
                  <p>Image not available</p>
                </div>
              ) : (
                <img
                  src={`http://localhost:8000/images/${result.image_id}.jpg`}
                  alt={`Similar product ${index + 1}`}
                  className="result-image"
                  loading="lazy"
                  onError={() => handleImageError(result.image_id)}
                />
              )}

              {/* Hover Overlay */}
              <div className="result-overlay">
                <div className="overlay-content">
                  <span className="view-icon">🔍</span>
                  <p>Click to view</p>
                </div>
              </div>
            </div>

            {/* Info */}
            <div className="result-info">
              <div className="similarity-bar-container">
                <div
                  className="similarity-bar"
                  style={{ width: `${result.similarity * 100}%` }}
                ></div>
              </div>
              <div className="result-details">
                <span className="similarity-score">
                  {(result.similarity * 100).toFixed(1)}% match
                </span>
                <span className="image-id">ID: {result.image_id}</span>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Modal for full image view */}
      {selectedImage && (
        <div className="modal-overlay" onClick={closeModal}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <button className="modal-close" onClick={closeModal}>
              ✕
            </button>
            <div className="modal-image-container">
              <img
                src={`http://localhost:8000/images/${selectedImage.image_id}.jpg`}
                alt="Full size"
                className="modal-image"
              />
            </div>
            <div className="modal-info">
              <h3>Product Details</h3>
              <div className="modal-details">
                <div className="detail-item">
                  <span className="detail-label">Image ID:</span>
                  <span className="detail-value">{selectedImage.image_id}</span>
                </div>
                <div className="detail-item">
                  <span className="detail-label">Similarity Score:</span>
                  <span className="detail-value">
                    {(selectedImage.similarity * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="detail-item">
                  <span className="detail-label">Cosine Distance:</span>
                  <span className="detail-value">
                    {(1 - selectedImage.similarity).toFixed(4)}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default ResultsGrid;