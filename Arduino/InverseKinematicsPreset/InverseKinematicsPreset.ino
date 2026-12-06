/*
 * ============================================================================
 * Lynxmotion AL5D Robotic Arm - Inverse Kinematics Pick & Place Preset Sequence
 * ============================================================================
 * This sketch:
 *   1. Initializes the arm in the default vertical pose with the gripper open (0°).
 *   2. Waits for the user to type 'start' (or 'preset' / 'run') in the Serial Monitor.
 *   3. Automatically executes the programmed Pick & Place sequence:
 *        - Step 1: Default start position (DH: [0, 90, 0, 0], Gripper: 0)
 *        - Step 2: Move to Pick target   (X: -0.02 m, Y: 0.20 m, Z: 0.01 m, Pitch: -90°)
 *        - Step 3: Close Gripper to 150°
 *        - Step 4: Lift back to Default  (DH: [0, 90, 0, 0], Gripper: 150)
 *        - Step 5: Move to Place target  (X: 0.10 m, Y: 0.10 m, Z: 0.05 m, Pitch: -90°)
 *        - Step 6: Open Gripper to 0°
 *        - Step 7: Return to Default upright pose (DH: [0, 90, 0, 0], Gripper: 0)
 *   4. Glides smoothly non-instantaneously between all positions to eliminate jerks.
 *   5. Still supports manual commands ('x y z [pitch]', 'vert', 'g <deg>', etc.).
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

// Safe physical limits for servos
const float SERVO_MIN_LIMIT[NUM_SERVOS] = { 0.0,   0.0,   0.0,   0.0,   0.0 };
const float SERVO_MAX_LIMIT[NUM_SERVOS] = { 180.0, 180.0, 180.0, 180.0, 180.0 };

// ============================================================================
// 4. SMOOTH MOTION CONTROLLER (NON-INSTANTANEOUS)
// ============================================================================
const unsigned long STEP_INTERVAL_MS = 20; // 50 Hz update rate
unsigned long lastStepTime = 0;

// Step size: 1.0 deg / 20 ms = 50 deg/second glide
float stepSizeDeg = 1.0;

// Start state: Default Completely Vertical Arm, Gripper open at 0°
// Servos: Base=0, Shoulder=90, Elbow=180, Wrist=90, Gripper=0
float currentJointDeg[4]            = { 0.0, 90.0, 0.0, 0.0 };
float currentServoAngle[NUM_SERVOS] = { 0.0, 90.0, 180.0, 90.0, 0.0 };
float targetServoAngle[NUM_SERVOS]  = { 0.0, 90.0, 180.0, 90.0, 0.0 };

String inputString = "";

// ============================================================================
// 5. INVERSE KINEMATICS (ANALYTICAL CLOSED-FORM)
// ============================================================================
bool solveIKFixedPitch(float x, float y, float z, float pitch_deg, float out_theta[4], float out_servo[4]) {
  float phi = pitch_deg * (PI / 180.0);

  // 1. Base Joint Angle (theta1)
  float r = sqrt(x * x + y * y);
  float theta1 = (r < 1e-5) ? 0.0 : atan2(y, x);

  // 2. Wrist Center Position (rw, zw)
  float rw = r - a_param[3] * cos(phi);
  float zw = (z - d_param[0]) - a_param[3] * sin(phi);

  // 3. Elbow Joint Angle (theta3) using Law of Cosines
  float D_sq = rw * rw + zw * zw;
  float D = sqrt(D_sq);

  float maxReach = a_param[1] + a_param[2];
  float minReach = fabs(a_param[1] - a_param[2]);

  if (D > maxReach + 0.0005 || D < minReach - 0.0005) {
    return false; // Out of reach
  }

  float cos_theta3 = (D_sq - a_param[1] * a_param[1] - a_param[2] * a_param[2]) / (2.0 * a_param[1] * a_param[2]);
  cos_theta3 = constrain(cos_theta3, -1.0, 1.0);

  // AL5D elbow is elbow-down (theta3 <= 0) to match physical servo 3 range [0, 180 deg]
  float sin_theta3 = -sqrt(1.0 - cos_theta3 * cos_theta3);
  float theta3 = atan2(sin_theta3, cos_theta3);

  // 4. Shoulder Joint Angle (theta2)
  float k1 = a_param[1] + a_param[2] * cos_theta3;
  float k2 = a_param[2] * sin_theta3;
  float theta2 = atan2(k1 * zw - k2 * rw, k1 * rw + k2 * zw);

  // 5. Wrist Joint Angle (theta4)
  float theta4 = phi - (theta2 + theta3);

  // Convert angles to degrees
  out_theta[0] = theta1 * (180.0 / PI);
  out_theta[1] = theta2 * (180.0 / PI);
  out_theta[2] = theta3 * (180.0 / PI);
  out_theta[3] = theta4 * (180.0 / PI);

  // Compute physical servo angles
  for (int i = 0; i < 4; i++) {
    out_servo[i] = SERVO_ZERO[i] + SERVO_DIR[i] * out_theta[i];
    if (out_servo[i] < SERVO_MIN_LIMIT[i] - 0.5 || out_servo[i] > SERVO_MAX_LIMIT[i] + 0.5) {
      return false; // Beyond hardware bounds
    }
  }

  return true;
}

// ============================================================================
// 6. SMOOTH MOTION ENGINE
// ============================================================================

// Non-blocking step called inside loop()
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

// Check if all servos have reached their targets
bool isMotionComplete() {
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (fabs(currentServoAngle[i] - targetServoAngle[i]) > 0.5) {
      return false;
    }
  }
  return true;
}

// Blocking move helper that keeps updateServosSmooth() running until arrived
void moveToPoseAndWait(const float targetServos[NUM_SERVOS], unsigned long pauseAfterMs = 600) {
  for (int i = 0; i < NUM_SERVOS; i++) {
    targetServoAngle[i] = targetServos[i];
  }
  while (!isMotionComplete()) {
    updateServosSmooth();
    delay(1);
  }
  if (pauseAfterMs > 0) {
    delay(pauseAfterMs);
  }
}

// ============================================================================
// 7. PRESET PICK & PLACE SEQUENCE
// ============================================================================
void runPresetSequence() {
  Serial.println(F("\n=================================================="));
  Serial.println(F(">>> STARTING PRESET PICK & PLACE SEQUENCE <<<"));
  Serial.println(F("=================================================="));

  float pose[NUM_SERVOS];
  float theta[4];
  float ikServos[4];

  // --------------------------------------------------------------------------
  // STEP 1: Default Start Position (DH: [0, 90, 0, 0], Gripper: 0)
  // --------------------------------------------------------------------------
  Serial.println(F("[Step 1/7] Moving to Start Position:"));
  Serial.println(F("  DH Angles: [0, 90, 0, 0] deg"));
  Serial.println(F("  Gripper:   0 deg (Open)"));
  pose[0] = 0.0;   // Base
  pose[1] = 90.0;  // Shoulder
  pose[2] = 180.0; // Elbow
  pose[3] = 90.0;  // Wrist
  pose[4] = 0.0;   // Gripper open
  moveToPoseAndWait(pose, 800);

  // --------------------------------------------------------------------------
  // STEP 2: Move to Pick Target (x=-0.02, y=0.20, z=0.01, pitch=-90)
  // --------------------------------------------------------------------------
  Serial.println(F("\n[Step 2/7] Moving to Pick Target (x=-0.02 m, y=0.20 m, z=0.01 m, pitch=-90 deg)..."));
  if (solveIKFixedPitch(-0.02, 0.20, 0.01, -90.0, theta, ikServos)) {
    Serial.print(F("  Calculated Servos: ["));
    for (int i = 0; i < 4; i++) {
      pose[i] = ikServos[i];
      Serial.print((int)round(ikServos[i]));
      Serial.print(F(", "));
    }
    pose[4] = 0.0; // Gripper stays open
    Serial.println(F("0] deg"));
    moveToPoseAndWait(pose, 800);
  } else {
    Serial.println(F("  [ERROR] Pick position is unreachable!"));
    return;
  }

  // --------------------------------------------------------------------------
  // STEP 3: Close Gripper to 150
  // --------------------------------------------------------------------------
  Serial.println(F("\n[Step 3/7] Closing Gripper to 150 deg (Grasp)..."));
  pose[4] = 150.0;
  moveToPoseAndWait(pose, 800);

  // --------------------------------------------------------------------------
  // STEP 4: Lift back to Default Position (DH: [0, 90, 0, 0], Gripper: 150)
  // --------------------------------------------------------------------------
  Serial.println(F("\n[Step 4/7] Lifting back to Default Position with payload..."));
  pose[0] = 0.0;
  pose[1] = 90.0;
  pose[2] = 180.0;
  pose[3] = 90.0;
  pose[4] = 150.0; // Gripper stays closed
  moveToPoseAndWait(pose, 800);

  // --------------------------------------------------------------------------
  // STEP 5: Move to Place Target (x=0.10, y=0.10, z=0.05, pitch=-90)
  // --------------------------------------------------------------------------
  Serial.println(F("\n[Step 5/7] Moving to Place Target (x=0.10 m, y=0.10 m, z=0.05 m, pitch=-90 deg)..."));
  if (solveIKFixedPitch(0.10, 0.10, 0.05, -90.0, theta, ikServos)) {
    Serial.print(F("  Calculated Servos: ["));
    for (int i = 0; i < 4; i++) {
      pose[i] = ikServos[i];
      Serial.print((int)round(ikServos[i]));
      Serial.print(F(", "));
    }
    pose[4] = 150.0; // Gripper stays closed
    Serial.println(F("150] deg"));
    moveToPoseAndWait(pose, 800);
  } else {
    Serial.println(F("  [ERROR] Place position is unreachable!"));
    return;
  }

  // --------------------------------------------------------------------------
  // STEP 6: Open Gripper to 0 (Release)
  // --------------------------------------------------------------------------
  Serial.println(F("\n[Step 6/7] Opening Gripper to 0 deg (Release)..."));
  pose[4] = 0.0;
  moveToPoseAndWait(pose, 800);

  // --------------------------------------------------------------------------
  // STEP 7: Return back to Default Upright Pose
  // --------------------------------------------------------------------------
  Serial.println(F("\n[Step 7/7] Returning to Default Upright Pose..."));
  pose[0] = 0.0;
  pose[1] = 90.0;
  pose[2] = 180.0;
  pose[3] = 90.0;
  pose[4] = 0.0;
  moveToPoseAndWait(pose, 500);

  Serial.println(F("\n=================================================="));
  Serial.println(F(">>> PRESET SEQUENCE COMPLETED SUCCESSFULLY! <<<"));
  Serial.println(F("=================================================="));
  Serial.println(F("Type 'start' to run again, or enter manual 'x y z [pitch]' coordinates."));
}

// ============================================================================
// 8. SETUP
// ============================================================================
void setup() {
  Serial.begin(115200);

  // Attach all servos and initialize to default upright pose with gripper open
  for (int i = 0; i < NUM_SERVOS; i++) {
    servos[i].attach(SERVO_PINS[i]);
    servos[i].write((int)round(currentServoAngle[i]));
  }

  delay(600);

  Serial.println(F("\n=================================================="));
  Serial.println(F(" AL5D ARM - INVERSE KINEMATICS PRESET CONTROLLER "));
  Serial.println(F("=================================================="));
  Serial.println(F("Arm ready in default upright pose (Gripper = 0 deg)."));
  Serial.println(F("\n--- COMMANDS ---"));
  Serial.println(F("  - RUN PRESET:     Type 'start', 'run', or 'preset'"));
  Serial.println(F("  - Manual Move:    'x y z pitch' (e.g. '0.25 0.10 0.15 0')"));
  Serial.println(F("  - Gripper:        'g <angle>' (e.g. 'g 150')"));
  Serial.println(F("  - Speed:          'speed <val>' (e.g. 'speed 0.5')"));
  Serial.println(F("--------------------------------------------------"));
  Serial.println(F("Waiting for 'start' command in Serial Monitor..."));
}

// ============================================================================
// 9. MAIN LOOP
// ============================================================================
void loop() {
  // 1. Process incoming Serial commands
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      inputString.trim();
      if (inputString.length() > 0) {

        // Command: 'start' / 'run' / 'preset' -> Execute programmed sequence
        if (inputString.equalsIgnoreCase("start") ||
            inputString.equalsIgnoreCase("run") ||
            inputString.equalsIgnoreCase("preset") ||
            inputString.equalsIgnoreCase("go")) {
          runPresetSequence();
        }
        // Command: 'vert' -> Vertical upright pose
        else if (inputString.equalsIgnoreCase("vert")) {
          float vertPose[NUM_SERVOS] = { 0.0, 90.0, 180.0, 90.0, 0.0 };
          moveToPoseAndWait(vertPose, 200);
          Serial.println(F("Moved to vertical upright pose."));
        }
        // Command: 'g <angle>' -> Gripper manual control
        else if (inputString.startsWith("g ") || inputString.startsWith("G ")) {
          int gAngle = constrain(inputString.substring(2).toInt(), 0, 180);
          targetServoAngle[4] = gAngle;
          Serial.print(F("Gripper moving to: "));
          Serial.print(gAngle);
          Serial.println(F(" deg"));
        }
        // Command: 'speed <val>'
        else if (inputString.startsWith("speed ") || inputString.startsWith("SPEED ")) {
          float spd = inputString.substring(6).toFloat();
          if (spd >= 0.1 && spd <= 5.0) {
            stepSizeDeg = spd;
            Serial.print(F("Glide speed set to: "));
            Serial.print(stepSizeDeg);
            Serial.println(F(" deg per step."));
          } else {
            Serial.println(F("Invalid speed! Use 0.1 to 5.0 (default 1.0)"));
          }
        }
        // Command: Manual Cartesian target 'x y z [pitch]'
        else {
          float vals[4];
          int count = 0;
          char buf[64];
          inputString.toCharArray(buf, sizeof(buf));
          char *token = strtok(buf, " ,");
          while (token != NULL && count < 4) {
            vals[count++] = atof(token);
            token = strtok(NULL, " ,");
          }

          if (count >= 3) {
            float tx = vals[0];
            float ty = vals[1];
            float tz = vals[2];
            float tpitch = (count == 4) ? vals[3] : -90.0;

            if (fabs(tx) > 2.0 || fabs(ty) > 2.0 || fabs(tz) > 2.0) {
              tx /= 1000.0; ty /= 1000.0; tz /= 1000.0;
            }

            float theta[4], servosOut[4];
            if (solveIKFixedPitch(tx, ty, tz, tpitch, theta, servosOut)) {
              for (int i = 0; i < 4; i++) {
                targetServoAngle[i] = servosOut[i];
              }
              Serial.println(F("Moving to manual target..."));
            } else {
              Serial.println(F("[ERROR] Manual target position is unreachable!"));
            }
          } else {
            Serial.println(F("Unknown command! Type 'start' to run preset, or 'x y z [pitch]'."));
          }
        }

        inputString = "";
      }
    } else {
      inputString += c;
    }
  }

  // 2. Continuous non-instantaneous motion update
  updateServosSmooth();
}
