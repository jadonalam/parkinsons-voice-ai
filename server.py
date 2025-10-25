"""
Web Server Module for Parki

This module provides a REST API server for the Parkinson's disease detection model.
It handles HTTP requests, processes audio uploads, and returns prediction results.
"""

import os
import tempfile
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from detect_parkinsons import predict_parkinsons
import uvicorn


# Create FastAPI app
app = FastAPI(
    title="Parki - Parkinson's Disease Detection API",
    description="API for detecting Parkinson's disease from audio samples",
    version="1.0.0"
)

# Add CORS middleware for web integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Parki - Parkinson's Disease Detection API",
        "version": "1.0.0",
        "endpoints": {
            "/analyze": "POST - Upload audio file for Parkinson's detection"
        }
    }


@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    """
    Analyze uploaded audio file for Parkinson's disease detection.
    
    Args:
        file: Uploaded audio file (any format supported by librosa)
        
    Returns:
        JSON response with prediction results and probabilities
    """
    # Validate file type
    if not file.filename.lower().endswith(('.wav', '.mp3', '.m4a', '.flac', '.ogg')):
        raise HTTPException(
            status_code=400, 
            detail="Unsupported file type. Please upload a WAV, MP3, M4A, FLAC, or OGG file."
        )
    
    # Create temporary file to save uploaded audio
    temp_file_path = None
    try:
        # Create temporary file with .wav extension
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
            temp_file_path = temp_file.name
            
            # Read uploaded file content
            content = await file.read()
            temp_file.write(content)
            temp_file.flush()
        
        # Run enhanced Parkinson's detection
        prediction, confidence, model_type, analysis_details = predict_parkinsons(temp_file_path)
        
        # Return enhanced JSON response
        return {
            "prediction": prediction,
            "confidence": round(confidence, 3),
            "healthy_prob": analysis_details['healthy_probability'],
            "pd_prob": analysis_details['parkinson_probability'],
            "model_used": model_type,
            "confidence_level": analysis_details['confidence_level'],
            "audio_analysis": {
                "length_seconds": round(analysis_details['audio_features']['audio_length'], 2),
                "tempo_bpm": round(analysis_details['audio_features']['tempo'], 1),
                "speech_segments": analysis_details['audio_features']['speech_segments']
            },
            "filename": file.filename,
            "timestamp": analysis_details.get('timestamp', None)
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing audio file: {str(e)}"
        )
    
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            os.unlink(temp_file_path)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "parki-api"}


if __name__ == "__main__":
    # Run the server
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
