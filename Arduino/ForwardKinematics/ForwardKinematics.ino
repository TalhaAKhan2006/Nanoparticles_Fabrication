/*
 * ============================================================================
 * Lynxmotion AL5D Robotic Arm - Forward Kinematics & Smooth Motion Controller
 * ============================================================================
 * This sketch:
 *   1. Computes the 4-DOF Forward Kinematics using the standard Denavit-Hartenberg
 *      (DH) convention, matching 'Kinematics/DHTable.py'.
 *   2. Correlates physical servo angles (0-180 deg) to the DH model:
 *        - DH [0, 0, 0, 0]   (Horizontal forward) -> Servos [0, 180, 180, 90]
 *          Tip position: X = 0.4075 m, Y = 0.0000 m, Z = 0.0700 m
 *        - DH [0, 90, 0, 0]  (Completely vertical) -> Servos [0, 90, 180, 90]
 *          Tip position: X = 0.0000 m, Y = 0.0000 m, Z = 0.4776 m
 *   3. Enforces NON-INSTANTANEOUS (smooth) movement to prevent the arm from
 *      whipping or jerking violently when changing positions.
 *
 * Pin Connections:
 *   - Pin 2: Base Servo      (Joint 1)
 *   - Pin 3: Shoulder Servo  (Joint 2)
 *   - Pin 4: Elbow Servo     (Joint 3)
 *   - Pin 5: Wrist Servo     (Joint 4)
 *   - Pin 6: Gripper Servo   (Joint 5)
 *
 * Serial Monitor Settings:
 *   - Baud rate: 115200
 *   - Line ending: Both NL & CR (or Newline)
 * ============================================================================
 */

#include <Servo.h>

// ============================================================================
// 1. HARDWARE CONFIGURATION & PIN ASSIGNMENTS
// ============================================================================
const int NUM_SERVOS = 5;
const int SERVO_PINS[NUM_SERVOS] = {2, 3, 4, 5, 6};
Servo servos[NUM_SERVOS];

// ============================================================================
// 2. DH PARAMETERS (meters & radians, matching DHTable.py)
// ============================================================================
const float a_param[4]     = { 0.0, 0.147, 0.17255, 0.088 };
const float d_param[4]     = { 0.07, 0.0, 0.0, 0.0 };
const float alpha_param[4] = { PI / 2.0, 0.0, 0.0, 0.0 };

// ============================================================================
// 3. DH-TO-SERVO CALIBRATION MAPPING
// ============================================================================
// Verified correlation: DH [0, 0, 0, 0] -> Servos [0, 180, 180, 90, 90]
// Formula: ServoAngle_i = SERVO_ZERO[i] + SERVO_DIR[i] * DH_Theta_i
const float SERVO_ZERO[NUM_SERVOS] = { 0.0, 180.0, 180.0, 90.0, 90.0 };
const float SERVO_DIR[4]          = { 1.0,  -1.0,   1.0,  1.0 };

// Minimum and maximum safe physical servo angles (degrees)
const int SERVO_MIN_LIMIT[NUM_SERVOS] = { 0,   0,   0,   0,   0 };
const int SERVO_MAX_LIMIT[NUM_SERVOS] = { 180, 180, 180, 180, 180 };

// ============================================================================
// 4. SMOOTH MOTION (NON-INSTANTANEOUS) STATE
// ============================================================================
// Update rate: every 20 ms (50 Hz, matching standard servo PWM rate)
const unsigned long STEP_INTERVAL_MS = 20;
unsigned long lastStepTime = 0;

// Step size in degrees per 20 ms.
// 1.0 deg / 20 ms = 50 deg/second (gentle, smooth motion).
float stepSizeDeg = 1.0; 

// Initial default pose: Completely Vertical Arm (DH: [0, 90, 0, 0])
// Servos: Base=0, Shoulder=90, Elbow=180, Wrist=90, Gripper=90
float currentJointDeg[4]          = { 0.0, 90.0, 0.0, 0.0 };
float currentServoAngle[NUM_SERVOS] = { 0.0, 90.0, 180.0, 90.0, 90.0 };
float targetServoAngle[NUM_SERVOS]  = { 0.0, 90.0, 180.0, 90.0, 90.0 };

String inputString = "";

// ============================================================================
// 5. MATRIX OPERATIONS & FORWARD KINEMATICS
// ============================================================================

// Multiply two 4x4 matrices: R = A * B
void multiply4x4(const float A[4][4], const float B[4][4], float R[4][4]) {
  float temp[4][4];
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      temp[i][j] = 0.0;
      for (int k = 0; k < 4; k++) {
        temp[i][j] += A[i][k] * B[k][j];
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      R[i][j] = temp[i][j];
    }
  }
}

// Calculate individual DH transformation matrix A_i (matching calculate_A in Python)
void calculate_A(float a, float alpha, float d, float theta, float A[4][4]) {
  float ca = cos(alpha);
  float sa = sin(alpha);
  float ct = cos(theta);
  float st = sin(theta);

  A[0][0] = ct;  A[0][1] = -st * ca;  A[0][2] =  st * sa;  A[0][3] = a * ct;
  A[1][0] = st;  A[1][1] =  ct * ca;  A[1][2] = -ct * sa;  A[1][3] = a * st;
  A[2][0] = 0;   A[2][1] =  sa;       A[2][2] =  ca;       A[2][3] = d;
  A[3][0] = 0;   A[3][1] =  0;        A[3][2] =  0;        A[3][3] = 1.0;
}

// Computes T = A1 @ A2 @ A3 @ A4 and extracts TCP (x, y, z)
void forwardKinematics(const float theta_deg[4], float T[4][4], float &x, float &y, float &z) {
  float theta[4];
  for (int i = 0; i < 4; i++) {
    theta[i] = theta_deg[i] * (PI / 180.0);
  }

  float A1[4][4], A2[4][4], A3[4][4], A4[4][4];
  calculate_A(a_param[0], alpha_param[0], d_param[0], theta[0], A1);
  calculate_A(a_param[1], alpha_param[1], d_param[1], theta[1], A2);
  calculate_A(a_param[2], alpha_param[2], d_param[2], theta[2], A3);
  calculate_A(a_param[3], alpha_param[3], d_param[3], theta[3], A4);

  float T12[4][4], T123[4][4];
  multiply4x4(A1, A2, T12);
  multiply4x4(T12, A3, T123);
  multiply4x4(T123, A4, T);

  x = T[0][3];
  y = T[1][3];
  z = T[2][3];
}

// ============================================================================
// 6. DH TO SERVO CONVERSION & SMOOTH INTERPOLATION
// ============================================================================

// Converts DH joint angles to physical servo targets (degrees)
void setTargetJointAngles(const float theta_deg[4]) {
  for (int i = 0; i < 4; i++) {
    currentJointDeg[i] = theta_deg[i];
    float sAngle = SERVO_ZERO[i] + SERVO_DIR[i] * theta_deg[i];
    targetServoAngle[i] = constrain(sAngle, SERVO_MIN_LIMIT[i], SERVO_MAX_LIMIT[i]);
  }
}

// Non-blocking smooth step called repeatedly inside loop()
// Moves each servo toward its target incrementally to eliminate jerking.
void updateServosSmooth() {
  unsigned long now = millis();
  if (now - lastStepTime < STEP_INTERVAL_MS) {
    return;
  }
  lastStepTime = now;

  for (int i = 0; i < NUM_SERVOS; i++) {
    if (currentServoAngle[i] < targetServoAngle[i]) {
      currentServoAngle[i] += stepSizeDeg;
      if (currentServoAngle[i] > targetServoAngle[i]) {
        currentServoAngle[i] = targetServoAngle[i];
      }
      servos[i].write((int)round(currentServoAngle[i]));
    } else if (currentServoAngle[i] > targetServoAngle[i]) {
      currentServoAngle[i] -= stepSizeDeg;
      if (currentServoAngle[i] < targetServoAngle[i]) {
        currentServoAngle[i] = targetServoAngle[i];
      }
      servos[i].write((int)round(currentServoAngle[i]));
    }
  }
}

// ============================================================================
// 7. SERIAL OUTPUT FORMATTING
// ============================================================================
void printKinematicsResults(const float theta_deg[4], const float T[4][4], float x, float y, float z) {
  Serial.println(F("\n=================================================="));
  Serial.println(F("              KINEMATICS & SERVO STATE            "));
  Serial.println(F("=================================================="));

  Serial.println(F("DH Joint Angles (deg):"));
  Serial.print(F("  Theta1 (Base):     ")); Serial.println(theta_deg[0], 1);
  Serial.print(F("  Theta2 (Shoulder): ")); Serial.println(theta_deg[1], 1);
  Serial.print(F("  Theta3 (Elbow):    ")); Serial.println(theta_deg[2], 1);
  Serial.print(F("  Theta4 (Wrist):    ")); Serial.println(theta_deg[3], 1);

  Serial.println(F("\nTarget Servo Angles (0-180 deg):"));
  Serial.print(F("  Servo 1 (Base):     ")); Serial.print((int)round(targetServoAngle[0])); Serial.println(F(" deg"));
  Serial.print(F("  Servo 2 (Shoulder): ")); Serial.print((int)round(targetServoAngle[1])); Serial.println(F(" deg"));
  Serial.print(F("  Servo 3 (Elbow):    ")); Serial.print((int)round(targetServoAngle[2])); Serial.println(F(" deg"));
  Serial.print(F("  Servo 4 (Wrist):    ")); Serial.print((int)round(targetServoAngle[3])); Serial.println(F(" deg"));
  Serial.print(F("  Servo 5 (Gripper):  ")); Serial.print((int)round(targetServoAngle[4])); Serial.println(F(" deg"));

  Serial.println(F("\nEnd-Effector Position (TCP):"));
  Serial.print(F("  x = ")); Serial.print(x, 4); Serial.print(F(" m  (")); Serial.print(x * 1000.0, 2); Serial.println(F(" mm)"));
  Serial.print(F("  y = ")); Serial.print(y, 4); Serial.print(F(" m  (")); Serial.print(y * 1000.0, 2); Serial.println(F(" mm)"));
  Serial.print(F("  z = ")); Serial.print(z, 4); Serial.print(F(" m  (")); Serial.print(z * 1000.0, 2); Serial.println(F(" mm)"));

  Serial.println(F("\nTransformation Matrix T:"));
  for (int i = 0; i < 4; i++) {
    Serial.print(F("  [ "));
    for (int j = 0; j < 4; j++) {
      if (T[i][j] >= 0) Serial.print(F(" "));
      Serial.print(T[i][j], 4);
      Serial.print(F("  "));
    }
    Serial.println(F("]"));
  }
  Serial.println(F("=================================================="));
  Serial.println(F("Gliding smoothly to target angles..."));
}

// ============================================================================
// 8. SETUP
// ============================================================================
void setup() {
  Serial.begin(115200);

  // Attach all servos and initialize them to the vertical pose
  for (int i = 0; i < NUM_SERVOS; i++) {
    servos[i].attach(SERVO_PINS[i]);
    servos[i].write((int)round(currentServoAngle[i]));
  }

  delay(600);

  Serial.println(F("\n=================================================="));
  Serial.println(F("   AL5D ARM - FORWARD KINEMATICS & SMOOTH MOTION  "));
  Serial.println(F("=================================================="));
  Serial.println(F("Arm initialized to default COMPLETELY VERTICAL pose:"));
  Serial.println(F("  DH Angles:    [ 0, 90, 0, 0 ]"));
  Serial.println(F("  Servo Angles: [ 0, 90, 180, 90, 90 ]"));

  float T[4][4];
  float x, y, z;
  forwardKinematics(currentJointDeg, T, x, y, z);
  printKinematicsResults(currentJointDeg, T, x, y, z);

  Serial.println(F("\n--- COMMANDS ---"));
  Serial.println(F("  - Enter 4 DH angles:  '0 0 0 0' (horizontal forward)"));
  Serial.println(F("  - Vertical pose:      'vert'"));
  Serial.println(F("  - DHTable test pose:  '90 90 -90 0'"));
  Serial.println(F("  - Gripper control:    'g <angle>' (e.g. 'g 120')"));
  Serial.println(F("  - Speed adjust:       'speed <deg_per_step>' (e.g. 'speed 0.5')"));
  Serial.println(F("--------------------------------------------------"));
}

// ============================================================================
// 9. LOOP
// ============================================================================
void loop() {
  // 1. Process incoming Serial Monitor commands
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      inputString.trim();
      if (inputString.length() > 0) {

        // Command: 'vert' -> Completely Vertical
        if (inputString.equalsIgnoreCase("vert")) {
          float vertAngles[4] = { 0.0, 90.0, 0.0, 0.0 };
          setTargetJointAngles(vertAngles);
          float T[4][4]; float x, y, z;
          forwardKinematics(vertAngles, T, x, y, z);
          printKinematicsResults(vertAngles, T, x, y, z);
        }
        // Command: 'speed <val>'
        else if (inputString.startsWith("speed ") || inputString.startsWith("SPEED ")) {
          float spd = inputString.substring(6).toFloat();
          if (spd > 0.1 && spd <= 5.0) {
            stepSizeDeg = spd;
            Serial.print(F("Movement speed set to: "));
            Serial.print(stepSizeDeg);
            Serial.println(F(" deg per step."));
          } else {
            Serial.println(F("Invalid speed! Use 0.1 to 5.0 (default is 1.0)"));
          }
        }
        // Command: 'g <val>' -> Gripper
        else if (inputString.startsWith("g ") || inputString.startsWith("G ")) {
          int gAngle = inputString.substring(2).toInt();
          gAngle = constrain(gAngle, 0, 180);
          targetServoAngle[4] = gAngle;
          Serial.print(F("Gripper moving smoothly to: "));
          Serial.print(gAngle);
          Serial.println(F(" deg"));
        }
        // Command: 4 DH joint angles separated by spaces
        else {
          float angles[4];
          int count = 0;
          char buf[64];
          inputString.toCharArray(buf, sizeof(buf));
          char *token = strtok(buf, " ,");
          while (token != NULL && count < 4) {
            angles[count++] = atof(token);
            token = strtok(NULL, " ,");
          }

          if (count == 4) {
            setTargetJointAngles(angles);
            float T[4][4]; float x, y, z;
            forwardKinematics(angles, T, x, y, z);
            printKinematicsResults(angles, T, x, y, z);
          } else {
            Serial.println(F("Invalid input! Enter 4 DH angles (e.g. '0 0 0 0' or '0 90 0 0')"));
          }
        }

        inputString = "";
      }
    } else {
      inputString += c;
    }
  }

  // 2. Non-instantaneous movement execution (runs continuously in background)
  updateServosSmooth();
}
