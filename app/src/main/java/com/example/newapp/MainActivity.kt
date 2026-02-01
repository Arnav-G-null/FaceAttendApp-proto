package com.example.newapp

import android.content.Intent
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.Toast
import androidx.activity.ComponentActivity

class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        val etRegNo = findViewById<EditText>(R.id.etRegNo)
        val btnAttendance = findViewById<Button>(R.id.btnAttendance)
        val btnRegister = findViewById<Button>(R.id.btnRegister)

        // 1. Handle "Mark Attendance" Click
        btnAttendance.setOnClickListener {
            val regNo = etRegNo.text.toString().trim()
            if (regNo.isNotEmpty()) {
                startCameraActivity(regNo, isRegistration = false)
            } else {
                Toast.makeText(this, "Please enter a Registration Number", Toast.LENGTH_SHORT).show()
            }
        }

        // 2. Handle "Register Student" Click
        btnRegister.setOnClickListener {
            val regNo = etRegNo.text.toString().trim()
            if (regNo.isNotEmpty()) {
                startCameraActivity(regNo, isRegistration = true)
            } else {
                Toast.makeText(this, "Enter Reg No to Register", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun startCameraActivity(regNo: String, isRegistration: Boolean) {
        val intent = Intent(this, SecondActivity::class.java)
        intent.putExtra("USER_NAME", regNo)
        intent.putExtra("IS_REGISTER_MODE", isRegistration) // Pass the mode flag
        startActivity(intent)
    }
}