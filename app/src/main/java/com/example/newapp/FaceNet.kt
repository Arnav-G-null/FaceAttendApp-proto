package com.example.newapp

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

class FaceNet(context: Context) {

    private val interpreter: Interpreter
    private val inputImageSize = 160 // FaceNet standard input size

    init {
        // Load model
        val modelBuffer = loadModelFile(context, "facenet.tflite")
        interpreter = Interpreter(modelBuffer)

        // Log model info for debugging
        val outputTensor = interpreter.getOutputTensor(0)
        Log.d("FaceNet", "Model Output Shape: ${outputTensor.shape().contentToString()}")
        Log.d("FaceNet", "Model Input Shape: ${interpreter.getInputTensor(0).shape().contentToString()}")
    }

    private fun loadModelFile(context: Context, modelName: String): ByteBuffer {
        val inputStream = context.assets.open(modelName)
        val modelBytes = inputStream.readBytes()
        val buffer = ByteBuffer.allocateDirect(modelBytes.size)
        buffer.order(ByteOrder.nativeOrder())
        buffer.put(modelBytes)
        buffer.rewind()
        return buffer
    }

    fun getEmbedding(face: Bitmap): FloatArray {
        val input = preprocess(face)

        // Robust Fix: Use ByteBuffer for output to avoid Shape Mismatches
        val outputTensor = interpreter.getOutputTensor(0)
        val outputBuffer = ByteBuffer.allocateDirect(outputTensor.numBytes())
        outputBuffer.order(ByteOrder.nativeOrder())

        // Run inference
        interpreter.run(input, outputBuffer)

        // Convert raw bytes to FloatArray
        outputBuffer.rewind()
        val floatCount = outputTensor.numBytes() / 4
        val outputFloats = FloatArray(floatCount)
        outputBuffer.asFloatBuffer().get(outputFloats)

        return outputFloats
    }

    private fun preprocess(bitmap: Bitmap): ByteBuffer {
        val resized = Bitmap.createScaledBitmap(bitmap, inputImageSize, inputImageSize, true)
        val buffer = ByteBuffer.allocateDirect(1 * inputImageSize * inputImageSize * 3 * 4)
        buffer.order(ByteOrder.nativeOrder())

        for (y in 0 until inputImageSize) {
            for (x in 0 until inputImageSize) {
                val pixel = resized.getPixel(x, y)
                // Normalize pixel values to [-1, 1]
                buffer.putFloat(((pixel shr 16 and 0xFF) - 128f) / 128f)
                buffer.putFloat(((pixel shr 8 and 0xFF) - 128f) / 128f)
                buffer.putFloat(((pixel and 0xFF) - 128f) / 128f)
            }
        }
        buffer.rewind()
        return buffer
    }
}