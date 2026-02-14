package com.example.newapp.utils

object Constants {
    // Face Recognition Thresholds
    const val SIMILARITY_THRESHOLD = 0.65f  // Cosine similarity (adjust 0.60-0.75)
    const val MIN_FACE_SIZE_RATIO = 0.15f
    const val MAX_HEAD_YAW = 15f
    const val MAX_HEAD_ROLL = 15f

    // Embedding Dimensions
    const val EMBEDDING_DIM = 512

    // Camera Settings
    const val EYE_CLOSED_THRESHOLD = 0.4f
    const val EYE_OPEN_THRESHOLD = 0.7f

    // API Timeouts
    const val CONNECT_TIMEOUT = 30L
    const val READ_TIMEOUT = 30L
    const val WRITE_TIMEOUT = 30L

    // Model Files
    const val FACENET_MODEL = "facenet_512.tflite"
    const val FACE_DETECTOR_MODEL = "blaze_face_short_range.tflite"
}
