package com.example.newapp

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View

class FaceOverlay(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    private val paint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }

    private var faceRect: RectF? = null
    private var smoothedRect: RectF? = null

    private val SMOOTHING_FACTOR = 0.9f
    // closer to 1 = smoother but slower

    fun setFace(
        rect: RectF?,
        imageWidth: Int,
        imageHeight: Int,
        isFrontCamera: Boolean
    ) {
        if (rect == null) {
            faceRect = null
            smoothedRect = null
            invalidate()
            return
        }

        val scaleX = width.toFloat() / imageWidth
        val scaleY = height.toFloat() / imageHeight

        val mapped = RectF(
            rect.left * scaleX,
            rect.top * scaleY,
            rect.right * scaleX,
            rect.bottom * scaleY
        )

        if (isFrontCamera) {
            val left = width - mapped.right
            val right = width - mapped.left
            mapped.left = left
            mapped.right = right
        }

        smoothedRect = if (smoothedRect == null) {
            mapped
        } else {
            RectF(
                lerp(smoothedRect!!.left, mapped.left),
                lerp(smoothedRect!!.top, mapped.top),
                lerp(smoothedRect!!.right, mapped.right),
                lerp(smoothedRect!!.bottom, mapped.bottom)
            )
        }

        faceRect = smoothedRect
        invalidate()
    }

    private fun lerp(old: Float, new: Float): Float {
        return old * SMOOTHING_FACTOR + new * (1 - SMOOTHING_FACTOR)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        faceRect?.let {
            canvas.drawRect(it, paint)
        }
    }
}
