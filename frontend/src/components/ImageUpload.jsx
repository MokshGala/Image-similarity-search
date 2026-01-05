import { useState, useRef } from 'react';
import './ImageUpload.css';

function ImageUpload({ onImageSelect, onSearch, loading }) {
  const [preview, setPreview] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [fileName, setFileName] = useState('');
  const fileInputRef = useRef(null);

  const handleFileChange = (file) => {
    if (file && file.type.startsWith('image/')) {
      // Create preview
      const reader = new FileReader();
      reader.onloadend = () => {
        setPreview(reader.result);
      };
      reader.readAsDataURL(file);

      setFileName(file.name);
      onImageSelect(file);
    } else {
      alert('Please select a valid image file (JPG, PNG, etc.)');
    }
  };

  const handleInputChange = (e) => {
    const file = e.target.files[0];
    handleFileChange(file);
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileChange(e.dataTransfer.files[0]);
    }
  };

  const handleClick = () => {
    fileInputRef.current?.click();
  };

  const handleClear = () => {
    setPreview(null);
    setFileName('');
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="image-upload-container">
      <div
        className={`upload-zone ${dragActive ? 'drag-active' : ''} ${preview ? 'has-preview' : ''}`}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
        onClick={handleClick}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          onChange={handleInputChange}
          className="file-input"
        />

        {preview ? (
          <div className="preview-container">
            <img src={preview} alt="Preview" className="preview-image" />
            <div className="preview-overlay">
              <button
                className="clear-button"
                onClick={(e) => {
                  e.stopPropagation();
                  handleClear();
                }}
              >
                ✕ Clear
              </button>
            </div>
          </div>
        ) : (
          <div className="upload-placeholder">
            <div className="upload-icon">
              <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
              </svg>
            </div>
            <h3>Upload Fashion Image</h3>
            <p className="upload-instruction">
              Click to browse or drag and drop
            </p>
            <p className="upload-hint">
              JPG, PNG, WEBP up to 10MB
            </p>
          </div>
        )}
      </div>

      {fileName && (
        <div className="file-info">
          <span className="file-icon">📎</span>
          <span className="file-name">{fileName}</span>
        </div>
      )}

      <button
        className="search-button"
        onClick={onSearch}
        disabled={!preview || loading}
      >
        {loading ? (
          <>
            <span className="spinner"></span>
            Searching...
          </>
        ) : (
          <>
            <span className="search-icon">🔍</span>
            Find Similar Images
          </>
        )}
      </button>
    </div>
  );
}

export default ImageUpload;